//! Compatibility API for existing F8E clients. New code uses fp8_linear.
pub use super::fp8_linear::*;
pub use super::fp8_linear::{
    select_mode as fp8_sm61_select_mode, Fp8Linear as Fp8Sm61Linear, Fp8Mode as Fp8Sm61Mode,
};

/// Historical helper retained for source compatibility. The generic executor
/// does not call it; its recipe is chosen by the active catalogue.
pub fn dp4a_launch_for_tokens(tokens: usize) -> (&'static str, usize) {
    if tokens >= 4 {
        ("fp8_sm61_dp4a_prefill4", 4)
    } else {
        ("fp8_sm61_dp4a_gemv", 1)
    }
}
