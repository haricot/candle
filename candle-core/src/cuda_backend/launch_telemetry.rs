use candle_kernel_telemetry::Handle;
use cudarc::driver::{sys, CudaEvent, DriverError, LaunchArgs, LaunchConfig, PushKernelArg};

/// Instrumented CUDA launch arguments, present only with
/// `cuda-kernel-telemetry`. Appending arguments and timing events keeps the
/// wrapper so a successful submission is counted exactly once.
pub struct CudaLaunchArgs<'a> {
    inner: LaunchArgs<'a>,
    evidence: &'a Handle,
}

impl<'a> CudaLaunchArgs<'a> {
    pub(super) fn new(inner: LaunchArgs<'a>, evidence: &'a Handle) -> Self {
        Self { inner, evidence }
    }

    pub fn record_kernel_launch(&mut self, flags: sys::CUevent_flags) -> &mut Self {
        self.inner.record_kernel_launch(flags);
        self
    }

    /// # Safety
    /// The kernel arguments and launch configuration must satisfy CUDA's
    /// requirements; see `cudarc::driver::LaunchArgs::launch`.
    pub unsafe fn launch(
        &mut self,
        config: LaunchConfig,
    ) -> Result<Option<(CudaEvent, CudaEvent)>, DriverError> {
        self.evidence
            .submission_result(unsafe { self.inner.launch(config) })
    }

    /// # Safety
    /// The kernel arguments and cooperative launch configuration must satisfy
    /// CUDA's requirements; see `LaunchArgs::launch_cooperative`.
    pub unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<Option<(CudaEvent, CudaEvent)>, DriverError> {
        self.evidence
            .submission_result(unsafe { self.inner.launch_cooperative(config) })
    }
}

// SAFETY: argument handling, lifetimes and stream tracking are unchanged.
unsafe impl<'a, T> PushKernelArg<T> for CudaLaunchArgs<'a>
where
    LaunchArgs<'a>: PushKernelArg<T>,
{
    fn arg(&mut self, arg: T) -> &mut Self {
        self.inner.arg(arg);
        self
    }
}

impl<'a> std::ops::Deref for CudaLaunchArgs<'a> {
    type Target = LaunchArgs<'a>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::ops::DerefMut for CudaLaunchArgs<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
