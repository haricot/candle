use super::{CudaError, WrapErr};
use candle_kernel_catalog::{Catalog, Directory, ImagePolicy};
use candle_kernels::{Id, Module};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::Ptx;
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/cuda_catalog.rs"));
}

const CATALOG_DIR: &str = "CANDLE_CUDA_KERNEL_CATALOG_DIR";
const IMAGE_MODE: &str = "CANDLE_CUDA_KERNEL_IMAGE_MODE";

pub(super) struct DeviceCatalog {
    catalog: Catalog<'static>,
    policy: ImagePolicy,
    trace: bool,
}

impl DeviceCatalog {
    pub(super) fn open(context: &CudaContext) -> crate::Result<Option<Self>> {
        let path = std::env::var_os(CATALOG_DIR);
        let mode = std::env::var_os(IMAGE_MODE);
        let (catalog, source) = match (embedded::INDEX, path) {
            (Some(_), Some(_)) => {
                crate::bail!("an embedded CUDA catalogue forbids {CATALOG_DIR}")
            }
            (Some(index), None) => (
                Catalog::read(index, |family, format| {
                    embedded::image(family, format.extension())
                        .map(Cow::Borrowed)
                        .ok_or_else(|| {
                            format!("embedded CUDA catalogue image missing for {family}")
                        })
                }),
                "embedded",
            ),
            (None, Some(path)) => {
                let read = || {
                    let dir = Directory::open(Path::new(&path))?;
                    Catalog::read(&dir.index()?, |family, format| dir.image(family, format))
                };
                (read(), "filesystem")
            }
            (None, None) => {
                if mode.is_some() {
                    crate::bail!("{IMAGE_MODE} requires a CUDA catalogue");
                }
                return Ok(None);
            }
        };
        let catalog = catalog.map_err(crate::Error::Msg)?;
        let (major, minor) = context.compute_capability().w()?;
        let actual = major * 10 + minor;
        if actual != i32::from(catalog.target_cc()) {
            crate::bail!(
                "CUDA catalogue targets sm{}, device is sm{actual}",
                catalog.target_cc()
            );
        }
        let policy = match (mode.as_deref(), catalog.policy()) {
            (None, policy) => policy,
            (Some(mode), policy) if mode == "auto" => policy,
            (Some(mode), policy) if mode == "ptx" && policy != ImagePolicy::CubinOnly => {
                ImagePolicy::Ptx
            }
            (Some(mode), policy) if mode == "cubin" && policy != ImagePolicy::Ptx => {
                ImagePolicy::CubinOnly
            }
            (Some(mode), _) => {
                crate::bail!("{IMAGE_MODE}={mode:?} conflicts with catalogue policy")
            }
        };
        let trace =
            std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_TRACE").is_some_and(|value| value == "1");
        if trace {
            eprintln!(
                "CANDLE_CUDA_KERNEL_CATALOG source={source} manifests={}",
                catalog.images().len()
            );
        }
        Ok(Some(Self {
            catalog,
            policy,
            trace,
        }))
    }

    pub(super) fn load(
        &self,
        context: &Arc<CudaContext>,
        module: &Module,
        entry: &str,
    ) -> crate::Result<Option<(Arc<CudaModule>, CudaFunction)>> {
        // Only use catalogue images for families with the same host launch
        // contract as the stock backend. Recipe-driven paths are independent.
        let family = match candle_kernels::ALL_IDS[module.index()] {
            Id::Affine => "affine",
            Id::Binary => "binary",
            Id::Cast => "cast",
            Id::Conv => "conv",
            Id::Fill => "fill",
            Id::Indexing => "indexing",
            Id::Sort => "sort",
            Id::Ternary => "ternary",
            Id::Quantized | Id::Reduce | Id::Unary => return Ok(None),
        };
        let Some(image) = self.catalog.images().get(family) else {
            return Ok(None);
        };

        let load = |ptx, format| {
            let module = context.load_module(ptx)?;
            let func = module.load_function(entry)?;
            if self.trace {
                eprintln!(
                    "CANDLE_CUDA_IMAGE_LOADED family={family} target=sm{} format={format}",
                    self.catalog.target_cc()
                );
            }
            Ok((module, func))
        };
        let load_ptx = || load(Ptx::from_src(image.ptx()), "ptx");
        let (module, func) = match (self.policy, image.cubin()) {
            (ImagePolicy::Ptx, _) => load_ptx(),
            (policy, Some(cubin)) => match load(Ptx::from_binary(cubin.to_vec()), "cubin") {
                Err(err) if policy == ImagePolicy::CubinPreferred => {
                    if self.trace {
                        eprintln!("CANDLE_CUDA_IMAGE_FALLBACK family={family} {err:?}");
                    }
                    load_ptx()
                }
                result => result,
            },
            (_, None) => crate::bail!("CUDA catalogue CUBIN missing for {family}"),
        }
        .map_err(|err: cudarc::driver::DriverError| {
            crate::Error::from(CudaError::Load {
                cuda: err,
                module_name: format!("CUDA catalogue {family}/{entry}"),
            })
        })?;
        Ok(Some((module, func)))
    }
}
