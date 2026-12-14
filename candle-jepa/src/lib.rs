//! Tensor operations for joint embedding prediction. The Pioupiou format
//! and its text representation live entirely in the adapter.
pub mod causal;
pub mod discrete;
pub mod ijepa;
pub mod lejepa;
#[cfg(feature = "sadl")]
pub mod lewm;
mod mask;
pub mod pioupiou;
#[cfg(feature = "sadl")]
pub mod sadl;
mod transformer;
pub use candle_core::Device;
pub use mask::PatchMask;
pub use transformer::TransformerConfig;

use candle_core::{Result, Tensor};

/// Cosines between a predicted vector [D] and a set of possible targets [K,D].
/// Clamp each norm separately to match Pioupiou v1.8 on zero vectors.
pub fn score_candidates(prediction: &Tensor, candidates: &Tensor) -> Result<Tensor> {
    let d = prediction.dims1()?;
    let (n, width) = candidates.dims2()?;
    if n == 0 || width != d || d == 0 {
        candle_core::bail!("expected a non-empty candidate matrix [K,{d}], got [{n},{width}]")
    }
    let norms = candidates.sqr()?.sum(1)?.sqrt()?.maximum(1e-6f64)?;
    let norm = prediction.sqr()?.sum_all()?.sqrt()?.maximum(1e-6f64)?;
    let dots = candidates.matmul(&prediction.unsqueeze(1)?)?.squeeze(1)?;
    dots.div(&norms.broadcast_mul(&norm)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn scores_cover_zero_and_sign() -> Result<()> {
        let v = Tensor::new(&[2f32, 0.], &Device::Cpu)?;
        let c = Tensor::new(&[[0f32, 0.], [-1., 0.], [3., 0.], [0., 1.]], &Device::Cpu)?;
        assert_eq!(
            score_candidates(&v, &c)?.to_vec1::<f32>()?,
            [0., -1., 1., 0.]
        );
        assert!(score_candidates(&v, &c.t()?).is_err());
        Ok(())
    }
}
