//! Host-side descriptions shared by Candle's CUDA catalogue producer and consumers.

pub mod bf16_recipe;
pub mod fp4_recipe;
pub mod fp8_recipe;
pub mod routed_recipe;

pub mod mmq_recipe;
pub mod native_admission;
mod registry;
#[cfg(feature = "telemetry")]
pub use candle_kernel_telemetry as telemetry;

pub use registry::*;
