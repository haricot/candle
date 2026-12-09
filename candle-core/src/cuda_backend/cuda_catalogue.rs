//! Admitted architecture-neutral CUDA catalogue for the current context.
use super::{dkr_image_policy::DkrImageMode, WrapErr};
use crate::Result;
use candle_kernels as kernels;
use cudarc::driver::CudaContext;
use dkr_kernel_registry::{ArtifactKey, VerifiedArtifact};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[path = "dkr_native_catalog.rs"]
mod native_catalog;
use native_catalog::{Catalogue, Directory, ImagePolicy};

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/cuda_native_embedded.rs"));
}

const CATALOG_DIR: &str = "CANDLE_CUDA_KERNEL_CATALOG_DIR";

pub(super) struct ExternalModules {
    catalogue: Arc<Catalogue>,
    cubin_families: HashMap<ArtifactKey, String>,
    trace: bool,
    device_cc: u32,
    mmq_limits: OnceLock<(i32, i32)>,
}
pub(super) fn family(index: usize) -> Option<&'static str> {
    [
        (kernels::AFFINE.index(), "affine"),
        (kernels::BINARY.index(), "binary"),
        (kernels::CAST.index(), "cast"),
        (kernels::CONV.index(), "conv"),
        (kernels::SORT.index(), "sort"),
        (kernels::FILL.index(), "fill"),
        (kernels::INDEXING.index(), "indexing"),
        (kernels::REDUCE.index(), "reduce"),
        (kernels::QUANTIZED.index(), "quantized"),
        (kernels::TERNARY.index(), "ternary"),
        (kernels::UNARY.index(), "unary"),
    ]
    .into_iter()
    .find_map(|(id, name)| (id == index).then_some(name))
}

impl ExternalModules {
    pub(super) fn from_env(context: &CudaContext) -> Result<Self> {
        let started = std::time::Instant::now();
        if std::env::var_os("CANDLE_DKR_S31_DIR").is_some() {
            crate::bail!("CANDLE_DKR_S31_DIR is no longer supported; convert the bundle and use {CATALOG_DIR}");
        }
        let root = std::env::var_os(CATALOG_DIR);
        let trace = std::env::var_os("CANDLE_DKR_TRACE").is_some();
        let (source, catalogue) = if let Some(index) = embedded::INDEX {
            if root.is_some() {
                crate::bail!("sealed CUDA catalogue forbids {CATALOG_DIR} runtime override");
            }
            if std::env::var_os("MISTRALRS_DKR_ARTIFACT_SOURCE").is_some_and(|s| s != "embedded") {
                crate::bail!("sealed CUDA catalogue requires embedded artifact source");
            }
            // Embedded bytes are immutable. Parse and hash once per process,
            // not once for every context that selects the same catalogue.
            static SEALED: OnceLock<std::result::Result<Arc<Catalogue>, String>> = OnceLock::new();
            let catalogue = SEALED
                .get_or_init(|| {
                    Catalogue::read(index, |family, format| {
                        embedded::image(family, format.suffix())
                            .map(<[u8]>::to_vec)
                            .ok_or_else(|| {
                                format!(
                                    "missing embedded CUDA catalogue file: {family}.{}",
                                    format.suffix()
                                )
                            })
                    })
                    .map(Arc::new)
                })
                .as_ref()
                .map_err(|e| crate::Error::Msg(e.clone()))?;
            ("embedded", Arc::clone(catalogue))
        } else {
            if std::env::var_os("MISTRALRS_DKR_ARTIFACT_SOURCE").is_some_and(|s| s != "filesystem")
            {
                crate::bail!("CUDA catalogue was not embedded; only filesystem mode is available");
            }
            let root = root.ok_or_else(|| {
                crate::Error::Msg(format!(
                "cuda-kernel-catalog requires {CATALOG_DIR} or CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR"
            ))
            })?;
            let dir = Directory::open(Path::new(&root)).map_err(crate::Error::Msg)?;
            let index = dir.index().map_err(crate::Error::Msg)?;
            (
                "filesystem",
                Arc::new(
                    Catalogue::read(&index, |name, format| dir.image(name, format))
                        .map_err(crate::Error::Msg)?,
                ),
            )
        };
        let (major, minor) = context.compute_capability().w()?;
        let device_cc = (major * 10 + minor) as u32;
        catalogue
            .inventory
            .admit_device(device_cc)
            .map_err(crate::Error::Msg)?;
        let mut cubin_families = HashMap::new();
        for (family, row) in &catalogue.images {
            if row.cubin.is_some()
                && cubin_families
                    .insert(row.ptx.key().clone(), family.clone())
                    .is_some()
            {
                crate::bail!("ambiguous PTX/CUBIN pairing for catalogue family {family}");
            }
        }
        if trace {
            eprintln!(
                "CANDLE_DKR_NATIVE_CATALOG source={source} manifests={}",
                catalogue.images.len()
            );
            eprintln!(
                "CANDLE_DKR_CATALOG_ADMISSION source={source} elapsed_us={}",
                started.elapsed().as_micros()
            );
        }
        Ok(Self {
            catalogue,
            cubin_families,
            trace,
            device_cc,
            mmq_limits: OnceLock::new(),
        })
    }

    pub(super) fn cubin_for(&self, artifact: &VerifiedArtifact) -> Option<(&str, &str, &[u8])> {
        let family = self.cubin_families.get(artifact.key())?;
        let cubin = self.catalogue.images.get(family)?.cubin.as_ref()?;
        Some((family, &cubin.sha256, &cubin.bytes))
    }

    pub(super) fn image_mode(&self, requested: DkrImageMode) -> DkrImageMode {
        match self.catalogue.policy {
            ImagePolicy::Ptx => DkrImageMode::Ptx,
            ImagePolicy::CubinOnly => DkrImageMode::Cubin,
            ImagePolicy::CubinPreferred => requested,
        }
    }

    pub(super) fn routed_recipe(&self) -> candle_kernels::catalog::routed_recipe::RoutedRecipe {
        self.catalogue.recipes.routed()
    }

    pub(super) fn bf16_recipe(&self) -> candle_kernels::catalog::bf16_recipe::Bf16Recipe<&str> {
        self.catalogue.recipes.bf16()
    }

    pub(super) fn fp4_recipe(&self) -> candle_kernels::catalog::fp4_recipe::Fp4Recipe<&str> {
        self.catalogue.recipes.fp4()
    }

    pub(super) fn fp8_recipe(&self) -> candle_kernels::catalog::fp8_recipe::Fp8Recipe<&str> {
        self.catalogue.recipes.fp8()
    }

    pub(super) fn mmq_configs(
        &self,
        context: &cudarc::driver::CudaContext,
        codec: &str,
        rows: u32,
        batch: u32,
        padded: u32,
    ) -> Result<(
        String,
        cudarc::driver::LaunchConfig,
        cudarc::driver::LaunchConfig,
    )> {
        use cudarc::driver::{result, sys::CUdevice_attribute as Attr, LaunchConfig};
        // These are immutable device attributes. Avoid two driver calls per
        // new shape/thread without caching failed queries or defaulting limits.
        let (warp, limit) = if let Some(&limits) = self.mmq_limits.get() {
            limits
        } else {
            let device = context.cu_device();
            let limit = unsafe {
                result::device::get_attribute(
                    device,
                    Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                )
            }
            .w()?;
            let warp = unsafe {
                result::device::get_attribute(device, Attr::CU_DEVICE_ATTRIBUTE_WARP_SIZE)
            }
            .w()?;
            let limits = (warp, limit);
            // Concurrent first callers may query the same immutable values.
            let _ = self.mmq_limits.set(limits);
            limits
        };
        let geometry = self
            .catalogue
            .recipes
            .mmq()
            .select(codec, rows, batch, padded, warp, limit)
            .map_err(|e| crate::Error::Msg(e.into()))?;
        Ok((
            geometry.matrix_key,
            LaunchConfig {
                grid_dim: geometry.quant_grid,
                block_dim: geometry.quant_block,
                shared_mem_bytes: 0,
            },
            LaunchConfig {
                grid_dim: geometry.matrix_grid,
                block_dim: geometry.matrix_block,
                shared_mem_bytes: geometry.matrix_shared,
            },
        ))
    }

    fn artifact(&self, name: &str) -> Option<&VerifiedArtifact> {
        self.catalogue.images.get(name).map(|row| &row.ptx)
    }

    pub(super) fn ptx(&self, index: usize) -> Option<&VerifiedArtifact> {
        family(index).and_then(|name| self.artifact(name))
    }

    pub(super) fn mmq_entry(&self, family: &str, key: &str) -> Option<(&VerifiedArtifact, &str)> {
        Some((
            self.artifact(family)?,
            self.catalogue
                .images
                .get(family)?
                .symbols
                .as_ref()?
                .get(key)?
                .as_str(),
        ))
    }

    pub(super) fn record_mmq_loaded(&self, family: &str) {
        if self.trace {
            eprintln!(
                "CANDLE_DKR_MODULE_LOADED family={family} target=sm{} source=external",
                self.device_cc
            );
        }
    }

    pub(super) fn mmvq_ptx(&self) -> Option<&VerifiedArtifact> {
        self.artifact("mmvq_gguf")
    }

    pub(super) fn record_mmvq_loaded(&self) {
        if self.trace {
            eprintln!(
                "CANDLE_DKR_MODULE_LOADED family=mmvq_gguf target=sm{} source=external",
                self.device_cc
            );
        }
    }

    pub(super) fn record_loaded(&self, index: usize) {
        if self.trace {
            if let Some(name) = family(index) {
                eprintln!(
                    "CANDLE_DKR_MODULE_LOADED family={name} target=sm{} source=external",
                    self.device_cc
                );
            }
        }
    }
}
