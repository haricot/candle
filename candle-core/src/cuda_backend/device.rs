use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, CpuStorageRef, DType, Layout, Result, Shape};
pub use candle_kernels as kernels;
pub use cudarc;
use cudarc::driver::CudaFunction;
use float8::F8E4M3;
use half::{bf16, f16};
use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use super::{CudaError, CudaStorage, CudaStorageSlice, WrapErr};

#[cfg(feature = "cuda-kernel-catalog")]
#[path = "cuda_catalogue.rs"]
mod cuda_catalogue;
#[cfg(feature = "cuda-kernel-catalog")]
#[path = "cuda_image_policy.rs"]
mod cuda_image_policy;
#[cfg(feature = "cuda-kernel-catalog")]
#[path = "cuda_typed_image.rs"]
mod cuda_typed_image;

/// Unique identifier for cuda devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

struct CudaRng(cudarc::curand::CudaRng);
unsafe impl Send for CudaRng {}

const CUDA_GRAPH_HTOD_CACHE_MAX_BYTES: usize = 4096;

type CudaGraphHtodCacheKey = (DeviceId, TypeId, Vec<u8>);
type CudaGraphHtodCache = HashMap<CudaGraphHtodCacheKey, Box<dyn Any>>;

thread_local! {
    static CUDA_GRAPH_HTOD_CACHE: RefCell<CudaGraphHtodCache> =
        RefCell::new(HashMap::new());
    static CUDA_GRAPH_HTOD_CACHE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[must_use]
pub struct CudaGraphHtodCacheGuard;

impl Drop for CudaGraphHtodCacheGuard {
    fn drop(&mut self) {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| {
            debug_assert!(depth.get() > 0);
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

#[cfg(not(feature = "cuda-kernel-catalog"))]
pub struct ModuleStore {
    mdls: [Option<Arc<cudarc::driver::CudaModule>>; kernels::ALL_IDS.len()],
}

type DriverModule = Arc<cudarc::driver::CudaModule>;

#[cfg(feature = "cuda-kernel-catalog")]
#[path = "cuda_cache_key.rs"]
mod cache_key;
#[cfg(feature = "cuda-kernel-catalog")]
use cache_key::{CacheKeyIdentity, CudaImageKey, CudaImageKeyRef};

#[cfg(feature = "cuda-kernel-catalog")]
struct LoadedCudaImage {
    module: DriverModule,
    functions: HashMap<String, CudaFunction>,
}

#[cfg(feature = "cuda-kernel-catalog")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum CudaCacheStatus {
    Hit,
    EntryLoaded,
    ImageLoaded,
}

#[derive(Clone)]
pub struct CudaDevice {
    id: DeviceId,
    context: Arc<cudarc::driver::CudaContext>,
    #[cfg(not(feature = "cuda-kernel-catalog"))]
    modules: Arc<RwLock<ModuleStore>>,
    custom_modules: Arc<RwLock<HashMap<String, DriverModule>>>,
    #[cfg(feature = "cuda-kernel-catalog")]
    images: Arc<RwLock<HashMap<CudaImageKey, LoadedCudaImage>>>,
    #[cfg(feature = "cuda-kernel-catalog")]
    cuda_catalogue: Arc<cuda_catalogue::ExternalModules>,
    #[cfg(feature = "cuda-kernel-catalog")]
    cuda_image_mode: cuda_image_policy::CudaImageMode,
    stream: Arc<cudarc::driver::CudaStream>,
    pub(crate) blas: Arc<cudarc::cublas::CudaBlas>,
    curand: Arc<Mutex<CudaRng>>,
    seed_value: Arc<RwLock<u64>>,
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({:?})", self.id)
    }
}

impl CudaDevice {
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn alloc<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        self.stream.alloc::<T>(len).w()
    }

    pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        self.stream.alloc_zeros::<T>(len).w()
    }

    pub fn enable_cuda_graph_htod_cache(&self) -> CudaGraphHtodCacheGuard {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        CudaGraphHtodCacheGuard
    }

    pub fn memcpy_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.memcpy_htod_capture_cached(src, dst);
        }
        self.stream.memcpy_htod(src, dst).w()
    }

    pub fn clone_dtoh<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::DevicePtr<T>>(
        &self,
        src: &Src,
    ) -> Result<Vec<T>> {
        self.check_capture_copy("clone_dtoh")?;
        self.stream.clone_dtoh(src).w()
    }

    pub fn memcpy_dtod<
        T,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.stream.memcpy_dtod(src, dst).w()
    }

    pub fn memcpy_dtoh<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::HostSlice<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.check_capture_copy("memcpy_dtoh")?;
        self.stream.memcpy_dtoh(src, dst).w()
    }

    pub fn clone_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.clone_htod_capture_cached(src);
        }
        self.stream.clone_htod(src).w()
    }

    fn check_capture_copy(&self, op: &str) -> Result<()> {
        if cuda_graph_htod_cache_enabled() {
            let is_capturing = self.cuda_graph_capture_active();
            if is_capturing {
                crate::bail!(
                    "{op} during CUDA graph capture: host/device copies are not \
                     permitted while capturing (use param cache for kernel parameters)"
                );
            }
        }
        Ok(())
    }

    fn memcpy_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        assert!(dst.len() >= src.len());
        if let Some(cached) = self.cached_htod_slice(src)? {
            return self.stream.memcpy_dtod(&cached, dst).w();
        }
        self.stream.memcpy_htod(src, dst).w()
    }

    fn clone_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if let Some(cached) = self.cached_htod_slice(src)? {
            return Ok(cached);
        }
        self.stream.clone_htod(src).w()
    }

    fn cached_htod_slice<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<Option<cudarc::driver::CudaSlice<T>>> {
        let (src_slice, _sync) = unsafe { src.stream_synced_slice(&self.stream) };
        let byte_len = std::mem::size_of_val(src_slice);
        if byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            if self.cuda_graph_capture_active() {
                crate::bail!("CUDA graph capture cannot upload uncached host data");
            }
            return Ok(None);
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(src_slice.as_ptr().cast::<u8>(), byte_len) }
                .to_vec();
        let key = (self.id, TypeId::of::<T>(), bytes);
        if let Some(cached) = CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|cached| {
                cached
                    .downcast_ref::<cudarc::driver::CudaSlice<T>>()
                    .cloned()
            })
        }) {
            return Ok(Some(cached));
        }
        if self.cuda_graph_capture_active() {
            crate::bail!("CUDA graph capture missing cached host data");
        }

        let cached = self.stream.clone_htod(src).w()?;
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, Box::new(cached.clone()));
        });
        Ok(Some(cached))
    }

    fn cuda_graph_capture_active(&self) -> bool {
        matches!(
            self.stream.capture_status(),
            Ok(status) if status != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        )
    }
}

pub(crate) fn cuda_graph_htod_cache_enabled() -> bool {
    CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.get() > 0)
}

pub struct CudaFunc {
    func: CudaFunction,
    stream: Arc<cudarc::driver::CudaStream>,
    #[cfg(feature = "cuda-kernel-telemetry")]
    evidence: candle_kernel_telemetry::Handle,
}

impl std::ops::Deref for CudaFunc {
    type Target = CudaFunction;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl CudaFunc {
    fn new(func: CudaFunction, stream: Arc<cudarc::driver::CudaStream>) -> Self {
        Self {
            func,
            stream,
            #[cfg(feature = "cuda-kernel-telemetry")]
            evidence: Default::default(),
        }
    }
    #[cfg(feature = "cuda-kernel-telemetry")]
    fn with_evidence(mut self, evidence: candle_kernel_telemetry::Handle) -> Self {
        evidence.record(candle_kernel_telemetry::Event::Resolved);
        self.evidence = evidence;
        self
    }

    #[cfg(all(feature = "cuda-kernel-catalog", feature = "cuda-kernel-telemetry"))]
    fn native_evidence(
        self,
        operation: &str,
        name: &str,
        artifact: &candle_kernel_catalog::VerifiedArtifact,
    ) -> Self {
        self.with_evidence(candle_kernel_telemetry::handle(
            candle_kernel_catalog::NATIVE_ABI,
            operation,
            name,
            artifact.key().sha256(),
            artifact.key().target_cc(),
        ))
    }
    pub fn into_cuda_function(self) -> CudaFunction {
        self.func
    }
}

#[macro_export]
macro_rules! builder_arg {
    ($b:ident, $($arg:expr),*) => {
        $(
            let __arg = $arg;
            $b.arg(&__arg);
        )*
    };
}

impl CudaFunc {
    #[cfg(not(feature = "cuda-kernel-telemetry"))]
    pub fn builder(&self) -> cudarc::driver::LaunchArgs<'_> {
        self.stream.launch_builder(&self.func)
    }

    #[cfg(feature = "cuda-kernel-telemetry")]
    pub fn builder(&self) -> super::CudaLaunchArgs<'_> {
        super::CudaLaunchArgs::new(self.stream.launch_builder(&self.func), &self.evidence)
    }
}

impl CudaDevice {
    pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        self.stream.clone()
    }

    /// When turned on, all cuda tensors **created after calling this function** will
    /// not track uses via cuda events.
    ///
    /// # Safety
    ///
    /// It is up to the user to ensure proper synchronization between multiple streams:
    /// - Ensure that no tensor is freed before a use on another stream is finished.
    /// - Ensure that a tensor is not used on another stream before allocation on the
    ///   allocating stream finishes.
    /// - Ensure that a tensor is not written two concurrently by multiple streams.
    pub unsafe fn disable_event_tracking(&self) {
        self.context.disable_event_tracking()
    }

    pub fn is_event_tracking(&self) -> bool {
        self.context.is_event_tracking()
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    /// The first successful load binds the caller-supplied module name to its
    /// PTX for this device. Use a new name to load different code.
    pub fn get_or_load_custom_func(
        &self,
        fn_name: &str,
        module_name: &str,
        ptx: &str,
    ) -> Result<CudaFunc> {
        let func = {
            let ms = self.custom_modules.read().unwrap();
            if let Some(module) = ms.get(module_name) {
                module.load_function(fn_name).w()?
            } else {
                drop(ms);
                let mut ms = self.custom_modules.write().unwrap();
                let module = self.context.load_module(ptx.into()).w()?;
                ms.insert(module_name.to_string(), module.clone());
                module.load_function(fn_name).w()?
            }
        };
        let function = CudaFunc::new(func, self.stream.clone());
        #[cfg(feature = "cuda-kernel-telemetry")]
        let function = function.with_evidence(candle_kernel_telemetry::handle(
            "candle.cuda.ptx",
            module_name,
            fn_name,
            "",
            0,
        ));
        Ok(function)
    }

    /// Driver admission for verified external images.
    #[cfg(feature = "cuda-kernel-catalog")]
    fn load_cuda_image_entry(
        &self,
        image: cudarc::nvrtc::Ptx,
        name: &str,
    ) -> Result<(DriverModule, CudaFunction)> {
        let module = self.context.load_module(image).w()?;
        let function = module.load_function(name).w()?;
        Ok((module, function))
    }

    /// The cache belongs to this CUDA context. Verified pairs keep
    /// separate identities; the immutable policy selects one image on
    /// admission. Failed admissions never cache a module.
    #[cfg(feature = "cuda-kernel-catalog")]
    fn resolve_cuda_image(
        &self,
        key: CudaImageKeyRef<'_>,
        name: &str,
        #[cfg(feature = "cuda-kernel-telemetry")] on_miss: impl FnOnce(),
        admit: impl FnOnce() -> Result<(DriverModule, CudaFunction)>,
    ) -> Result<(CudaFunc, CudaCacheStatus)> {
        if let Some(function) = self
            .images
            .read()
            .unwrap()
            .get(&key as &dyn CacheKeyIdentity)
            .and_then(|image| image.functions.get(name))
        {
            return Ok((
                CudaFunc::new(function.clone(), self.stream.clone()),
                CudaCacheStatus::Hit,
            ));
        }
        let mut images = self.images.write().unwrap();
        let (function, status) = if let Some(image) = images.get_mut(&key as &dyn CacheKeyIdentity)
        {
            if let Some(function) = image.functions.get(name) {
                (function.clone(), CudaCacheStatus::Hit)
            } else {
                #[cfg(feature = "cuda-kernel-telemetry")]
                on_miss();
                let function = image.module.load_function(name).w()?;
                image.functions.insert(name.to_owned(), function.clone());
                (function, CudaCacheStatus::EntryLoaded)
            }
        } else {
            #[cfg(feature = "cuda-kernel-telemetry")]
            on_miss();
            let (module, function) = admit()?;
            images.insert(
                key.owned(),
                LoadedCudaImage {
                    module,
                    functions: HashMap::from([(name.to_owned(), function.clone())]),
                },
            );
            (function, CudaCacheStatus::ImageLoaded)
        };
        Ok((CudaFunc::new(function, self.stream.clone()), status))
    }

    /// Shared content-addressed module/function cache. Both ABI adapters validate
    /// semantic arguments before using this transport. Context ownership remains here.
    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn get_or_load_catalogue_function(
        &self,
        artifact: &candle_kernel_catalog::VerifiedArtifact,
        name: &str,
    ) -> Result<(CudaFunc, bool)> {
        #[cfg(feature = "cuda-kernel-telemetry")]
        use candle_kernel_telemetry::{self as telemetry, Event};
        #[cfg(feature = "cuda-kernel-telemetry")]
        let ev = telemetry::handle(
            "transport",
            "verified_module",
            name,
            artifact.key().sha256(),
            artifact.key().target_cc(),
        );
        if !artifact.has_entry(name) {
            #[cfg(feature = "cuda-kernel-telemetry")]
            ev.record(Event::Rejected);
            crate::bail!("CUDA catalogue entry absent: {name}");
        }
        let cubin = self.cuda_catalogue.cubin_for(artifact);
        let cubin_sha = cubin.map(|(_, sha, _)| sha);
        let key = CudaImageKeyRef::Native(artifact.key(), cubin_sha);
        let (func, status) = self.resolve_cuda_image(key, name, #[cfg(feature = "cuda-kernel-telemetry")] || ev.record(Event::FunctionMiss), || {
            let (major, minor) = self.context.compute_capability().w()?;
            if (major as u32) * 10 + (minor as u32) < artifact.key().target_cc() {
                #[cfg(feature = "cuda-kernel-telemetry")]
                ev.record(Event::Rejected);
                crate::bail!("CUDA catalogue artifact architecture exceeds device");
            }
            let mode = self.cuda_catalogue.image_mode(self.cuda_image_mode);
            let family = cubin.map_or("", |(family, _, _)| family);
            let load_ptx = || {
                let (module, func) = self.load_cuda_image_entry(artifact.ptx().into(), name)?;
                if std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_TRACE").is_some() {
                    eprintln!(
                        "CANDLE_CUDA_IMAGE_LOADED family={family} target=sm{} format=ptx ptx_sha256={}",
                        artifact.key().target_cc(), artifact.key().sha256()
                    );
                }
                Ok((module, func))
            };
            let load_cubin = |bytes: &[u8]| {
                let (module, func) = self.load_cuda_image_entry(
                    cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()), name,
                )?;
                if std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_TRACE").is_some() {
                    eprintln!(
                        "CANDLE_CUDA_IMAGE_LOADED family={family} target=sm{} format=cubin cubin_sha256={} ptx_sha256={}",
                        artifact.key().target_cc(), cubin_sha.unwrap_or_default(), artifact.key().sha256()
                    );
                }
                Ok((module, func))
            };
            let (module, func) = mode.load_verified(
                cubin.map(|(_, _, bytes)| bytes),
                load_ptx,
                load_cubin,
                || crate::Error::Msg("catalogue CUBIN missing: refusing PTX fallback".into()),
                |err| eprintln!(
                    "CANDLE_CUDA_CATALOG_IMAGE_FALLBACK family={family} cubin_error={err} selected=ptx reason=module_admission_failure"
                ),
            )?;
            Ok((module, func))
        })?;
        #[cfg(feature = "cuda-kernel-telemetry")]
        match status {
            CudaCacheStatus::Hit => ev.record(Event::FunctionHit),
            CudaCacheStatus::ImageLoaded => ev.record(Event::ModuleLoaded),
            CudaCacheStatus::EntryLoaded => (),
        }
        #[cfg(feature = "cuda-kernel-telemetry")]
        let func = func.with_evidence(ev);
        Ok((func, status == CudaCacheStatus::ImageLoaded))
    }

    pub fn get_or_load_func(&self, fn_name: &str, mdl: &kernels::Module) -> Result<CudaFunc> {
        #[cfg(feature = "cuda-kernel-catalog")]
        {
            let packages = &self.cuda_catalogue;
            let family = cuda_catalogue::family(mdl.index()).ok_or_else(|| {
                crate::Error::Msg(format!(
                    "no CUDA catalogue family for module {} / {fn_name}",
                    mdl.index()
                ))
            })?;
            let artifact = packages.ptx(mdl.index()).ok_or_else(|| {
                crate::Error::Msg(format!(
                    "native CUDA catalogue missing required family {family}"
                ))
            })?;
            let (func, first) = self.get_or_load_catalogue_function(artifact, fn_name)?;
            if first {
                packages.record_loaded(mdl.index());
            }
            #[cfg(feature = "cuda-kernel-telemetry")]
            let func = func.native_evidence(family, fn_name, artifact);
            Ok(func)
        }
        #[cfg(not(feature = "cuda-kernel-catalog"))]
        {
            let func = {
                let ms = self.modules.read().unwrap();
                if let Some(module) = ms.mdls[mdl.index()].as_ref() {
                    module.load_function(fn_name).w()?
                } else {
                    drop(ms);
                    let mut ms = self.modules.write().unwrap();
                    let ptx = mdl.static_ptx().ok_or_else(|| {
                        crate::Error::Msg(format!(
                            "built-in PTX omitted for module {} / {fn_name}",
                            mdl.index()
                        ))
                    })?;
                    let module = self.context.load_module(ptx.into()).w()?;
                    ms.mdls[mdl.index()] = Some(module.clone());
                    module.load_function(fn_name).w()?
                }
            };
            let f = CudaFunc::new(func, self.stream.clone());
            #[cfg(feature = "cuda-kernel-telemetry")]
            let f = f.with_evidence(candle_kernel_telemetry::handle(
                "candle.cuda.builtin.ptx",
                "builtin",
                fn_name,
                "",
                0,
            ));
            Ok(f)
        }
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmvq_max_batch(&self) -> usize {
        self.cuda_catalogue.routed_recipe().max_batch
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmvq_workspace(
        &self,
        k: usize,
        n: usize,
        batch: usize,
    ) -> Result<(usize, usize, usize)> {
        self.cuda_catalogue
            .routed_recipe()
            .mmvq_workspace(k, n, batch)
            .map_err(|e| crate::Error::Msg(e.into()))
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmvq_plan(
        &self,
        codec: &str,
        tag: &str,
        k: usize,
        padded: usize,
        n: usize,
        batch: usize,
    ) -> Result<(
        CudaFunc,
        CudaFunc,
        cudarc::driver::LaunchConfig,
        cudarc::driver::LaunchConfig,
    )> {
        let catalog = &self.cuda_catalogue;
        let p = catalog
            .routed_recipe()
            .mmvq(codec, tag, k, padded, n, batch)
            .map_err(|e| crate::Error::Msg(e.into()))?;
        let quant = self.catalogue_mmvq_func(&p.quant)?;
        let matrix = self.catalogue_mmvq_func(&p.matrix)?;
        Ok((
            quant,
            matrix,
            Self::routed_config(p.qcfg),
            Self::routed_config(p.mcfg),
        ))
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    fn routed_config(p: super::routed_recipe::Geometry) -> cudarc::driver::LaunchConfig {
        cudarc::driver::LaunchConfig {
            grid_dim: p.grid,
            block_dim: p.block,
            shared_mem_bytes: p.shared,
        }
    }

    /// A selected catalogue never silently falls back for unsupported MoE dtypes.
    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn catalogue_moe_admit(&self, gguf: bool, dtype: DType) -> Result<()> {
        let catalog = &self.cuda_catalogue;
        let tag = match dtype {
            DType::F16 => "f16",
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            _ => "unsupported",
        };
        if !catalog.routed_recipe().moe_accepts(gguf, tag) {
            crate::bail!("selected native MoE catalogue does not admit {dtype:?}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn catalogue_moe_simt_plan(
        &self,
        e: usize,
        n: usize,
        k: usize,
        m: usize,
    ) -> Result<[cudarc::driver::LaunchConfig; 3]> {
        let c = &self.cuda_catalogue;
        Ok(c.routed_recipe()
            .simt(e, n, k, m)
            .map_err(|e| crate::Error::Msg(e.into()))?
            .map(Self::routed_config))
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn catalogue_moe_gguf_plan(
        &self,
        codec: &str,
        n: usize,
        k: usize,
        r: usize,
        m: usize,
    ) -> Result<(
        usize,
        usize,
        cudarc::driver::LaunchConfig,
        cudarc::driver::LaunchConfig,
    )> {
        let c = &self.cuda_catalogue;
        let p = c
            .routed_recipe()
            .gguf(codec, n, k, r, m)
            .map_err(|e| crate::Error::Msg(e.into()))?;
        Ok((
            p.padded,
            p.scratch,
            Self::routed_config(p.qcfg),
            Self::routed_config(p.mcfg),
        ))
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmvq_func(&self, name: &str) -> Result<CudaFunc> {
        let packages = &self.cuda_catalogue;
        let artifact = packages
            .mmvq_ptx()
            .ok_or_else(|| crate::Error::Msg("CUDA catalogue MMVQ package missing".into()))?;
        let (func, first) = self.get_or_load_catalogue_function(artifact, name)?;
        if first {
            packages.record_mmvq_loaded();
        }
        #[cfg(feature = "cuda-kernel-telemetry")]
        let func = func.native_evidence("mmvq_gguf", name, artifact);
        Ok(func)
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn bf16_matmul_route(&self) -> super::bf16_recipe::Bf16MatmulRoute {
        self.cuda_catalogue.bf16_recipe().matmul
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn fp4_launch_recipe(&self) -> crate::quantized::fp4_recipe::Fp4Recipe<&str> {
        self.cuda_catalogue.fp4_recipe()
    }

    pub(crate) fn mxfp4_launch_recipe(&self) -> crate::quantized::fp4_recipe::MxFp4Recipe<'_> {
        #[cfg(feature = "cuda-kernel-catalog")]
        {
            self.fp4_launch_recipe().mxfp4()
        }
        #[cfg(not(feature = "cuda-kernel-catalog"))]
        {
            BUILTIN_MXFP4
        }
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn fp8_launch_recipe(&self) -> crate::quantized::fp8_recipe::Fp8Recipe<&str> {
        self.cuda_catalogue.fp8_recipe()
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmq_configs(
        &self,
        codec: &str,
        rows: u32,
        batch: u32,
        padded: u32,
    ) -> Result<(
        String,
        cudarc::driver::LaunchConfig,
        cudarc::driver::LaunchConfig,
    )> {
        let packages = &self.cuda_catalogue;
        packages.mmq_configs(&self.context, codec, rows, batch, padded)
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub(crate) fn catalogue_mmq_func(&self, family: &str, key: &str) -> Result<CudaFunc> {
        let packages = &self.cuda_catalogue;
        let (artifact, name) = packages
            .mmq_entry(family, key)
            .ok_or_else(|| crate::Error::Msg(format!("unknown native entry {family}/{key}")))?;
        let (func, first) = self.get_or_load_catalogue_function(artifact, name)?;
        if first {
            packages.record_mmq_loaded(family);
        }
        #[cfg(feature = "cuda-kernel-telemetry")]
        let func = func.native_evidence(family, name, artifact);
        Ok(func)
    }

    /// Experimental native MoE provider; caller must uphold tensor/stream ABI.
    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn cuda_kernel_catalogue_enabled(&self) -> bool {
        true
    }

    #[cfg(feature = "cuda-kernel-catalog")]
    pub fn catalogue_moe_function(&self, family: &str, key: &str) -> Result<CudaFunc> {
        if !matches!(family, "moe_simt_f16" | "moe_gguf") {
            crate::bail!("invalid CUDA catalogue MoE family");
        }
        self.catalogue_mmq_func(family, key)
    }

    pub fn cublas_handle(&self) -> Arc<cudarc::cublas::CudaBlas> {
        self.blas.clone()
    }
}

impl CudaDevice {
    pub fn new_with_stream(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.new_stream().w()?;
        Self::from_context_and_stream(context, stream)
    }

    fn from_context_and_stream(
        context: Arc<cudarc::driver::CudaContext>,
        stream: Arc<cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        #[cfg(feature = "cuda-kernel-catalog")]
        let cuda_catalogue = Arc::new(cuda_catalogue::ExternalModules::from_env(&context)?);
        #[cfg(feature = "cuda-kernel-catalog")]
        let cuda_image_mode = {
            let mode = cuda_image_policy::CudaImageMode::from_environment()?;
            if std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_TRACE").is_some() {
                eprintln!(
                    "CANDLE_CUDA_CATALOG_IMAGE_POLICY requested={} selected={}",
                    mode.as_str(),
                    cuda_catalogue.image_mode(mode).as_str()
                );
            }
            mode
        };
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        Ok(Self {
            id: DeviceId::new(),
            context,
            stream,
            blas: Arc::new(blas),
            curand: Arc::new(Mutex::new(CudaRng(curand))),
            #[cfg(not(feature = "cuda-kernel-catalog"))]
            modules: Arc::new(RwLock::new(ModuleStore {
                mdls: [const { None }; kernels::ALL_IDS.len()],
            })),
            custom_modules: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "cuda-kernel-catalog")]
            images: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "cuda-kernel-catalog")]
            cuda_catalogue,
            #[cfg(feature = "cuda-kernel-catalog")]
            cuda_image_mode,
            seed_value: Arc::new(RwLock::new(299792458)),
        })
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn new(ordinal: usize) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.per_thread_stream();
        Self::from_context_and_stream(context, stream)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        // We do not call set_seed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        let mut curand = self.curand.lock().unwrap();
        curand.0 = cudarc::curand::CudaRng::new(seed, self.stream.clone()).w()?;
        *self.seed_value.write().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Cuda {
            gpu_id: self.context.ordinal(),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc_zeros::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc_zeros::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc_zeros::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc_zeros::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc_zeros::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc_zeros::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc_zeros::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc_zeros::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc_zeros::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc_zeros::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        let slice = match dtype {
            // TODO: Add support for F16 and BF16 though this is likely to require some upstream
            // cudarc changes.
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_uniform",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count)? };
                curand.0.fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_uniform",
                })
                .w()?
            }
        };
        let slice = if lo == 0. && up == 1.0 {
            slice
        } else {
            use super::utils::Map1;
            let layout = Layout::contiguous(shape);
            super::Affine(up - lo, lo).map(&slice, self, &layout)?
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<CudaStorage> {
        // TODO: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        // curand can only generate an odd number of values.
        // https://github.com/huggingface/candle/issues/734
        let elem_count_round = if elem_count % 2 == 1 {
            elem_count + 1
        } else {
            elem_count
        };
        let slice = match dtype {
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_normal",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count_round)? };
                curand
                    .0
                    .fill_with_normal(&mut data, mean as f32, std as f32)
                    .w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count_round)? };
                curand.0.fill_with_normal(&mut data, mean, std).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_normal",
                })
                .w()?
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let slice = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorageRef::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorageRef::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorageRef::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorageRef::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorageRef::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorageRef::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorageRef::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorageRef::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorageRef::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorageRef::F4(_)
            | CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: T::DTYPE,
                    op: "storage_from_slice",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_owned",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(crate::Error::wrap)?;
        Ok(())
    }
}

#[cfg(all(test, not(feature = "cuda-kernel-catalog")))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn custom_ptx_keeps_module_when_entry_is_missing() -> Result<()> {
        const PTX: &str = ".version 6.0\n.target sm_50\n.address_size 64\n\
            .visible .entry first() { ret; }\n\
            .visible .entry second() { ret; }\n";
        let device = CudaDevice::new(0)?;
        let name = "custom_cache_test";
        assert!(device
            .get_or_load_custom_func("missing", name, PTX)
            .is_err());
        // The module is cached as soon as the driver loads the PTX.
        device.get_or_load_custom_func("second", name, "invalid PTX")?;
        assert!(device
            .get_or_load_custom_func("missing", name, PTX)
            .is_err());
        device
            .clone()
            .get_or_load_custom_func("first", name, "invalid PTX")?;
        Ok(())
    }
}

#[cfg(not(feature = "cuda-kernel-catalog"))]
const BUILTIN_MXFP4: crate::quantized::fp4_recipe::MxFp4Recipe<'static> =
    crate::quantized::fp4_recipe::MxFp4Recipe {
        vector: [
            "mul_mat_vec_mxfp4_q8_1_cuda1",
            "mul_mat_vec_mxfp4_q8_1_cuda2",
            "mul_mat_vec_mxfp4_q8_1_cuda3",
            "mul_mat_vec_mxfp4_q8_1_cuda4",
            "mul_mat_vec_mxfp4_q8_1_cuda5",
            "mul_mat_vec_mxfp4_q8_1_cuda6",
            "mul_mat_vec_mxfp4_q8_1_cuda7",
            "mul_mat_vec_mxfp4_q8_1_cuda8",
        ],
        matrix: "mul_mat_mxfp4",
        indexed: "indexed_moe_forward_mxfp4_q8_1",
        warp: 32,
        matrix_warps: 4,
    };
