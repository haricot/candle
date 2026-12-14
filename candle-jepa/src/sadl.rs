//! Supply and Demand Loss, CPU implementation of the reference excitation mode.
//! See zju3dv/SADL at 45dc31a0 and the accompanying MIT notice in SADL-LICENSE.
//! Both representations use [views, samples, features] here. Only the penalty
//! detaches Z. The original task and SIGReg gradients are left intact.
use crate::lejepa::{self, LeJepa, SigReg};
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor};
use nalgebra::{linalg::Cholesky, DMatrix, Dyn};

const EPS: f64 = 1e-6;
const RIDGE: f64 = 1e-3;
const SNR: f64 = 9.0;

#[derive(Clone, Copy, Debug)]
pub struct Sadl {
    /// Weight on the additional, one-sided penalty.
    pub weight: f64,
}

impl Default for Sadl {
    fn default() -> Self {
        Self { weight: 0.01 }
    }
}

pub struct Loss {
    pub total: Tensor,
    pub base: lejepa::Loss,
    pub supply: Supply,
}

pub struct Supply {
    /// Unweighted penalty, differentiable with respect to H only.
    pub penalty: Tensor,
    pub q_reg: f64,
    pub q_exc: f64,
    pub demand: f64,
    pub k_exc: f64,
    pub k_tr: f64,
}

impl Supply {
    pub fn capacity(&self) -> f64 {
        self.k_exc.min(self.k_tr)
    }
}

fn factor(n: usize, data: &[f64]) -> Result<Cholesky<f64, Dyn>> {
    if !data.iter().all(|v| v.is_finite()) {
        candle_core::bail!("non-finite SADL covariance")
    }
    DMatrix::from_row_slice(n, n, data)
        .cholesky()
        .ok_or_else(|| candle_core::Error::Msg("SADL matrix is not positive definite".into()))
}

// The only factorization on the differentiable path is log det of an SPD matrix.
// d log det(A) / dA = A^(-T). Recompute the factor during backward to avoid
// caching additional dense matrices on the tape. First-order gradients only.
struct SpdLogDet;
impl CustomOp1 for SpdLogDet {
    fn name(&self) -> &'static str {
        "sadl-logdet"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let (n, m) = layout.shape().dims2()?;
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("expected a contiguous SADL matrix")
        };
        if n == 0 || n != m {
            candle_core::bail!("expected a nonempty square matrix")
        }
        let det = factor(n, &storage.as_slice::<f64>()?[start..end])?.ln_determinant();
        Ok((CpuStorage::F64(vec![det]), Shape::from(())))
    }

    fn bwd(&self, x: &Tensor, _: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let inv_t = inverse_transpose(x)?;
        Ok(Some(inv_t.broadcast_mul(grad)?))
    }
}

fn inverse_transpose(x: &Tensor) -> Result<Tensor> {
    let n = x.dim(0)?;
    let inv = factor(n, &x.flatten_all()?.to_vec1::<f64>()?)?.inverse();
    // nalgebra's column-major storage becomes the transpose in Candle.
    Tensor::from_slice(inv.as_slice(), (n, n), x.device())
}

fn logdet(x: Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op1(SpdLogDet)
}

fn flatten(x: &Tensor) -> Result<Tensor> {
    let (v, n, d) = x.dims3()?;
    if v == 0
        || n == 0
        || d == 0
        || v * n < 2
        || !x.device().is_cpu()
        || !matches!(x.dtype(), DType::F32 | DType::F64)
    {
        candle_core::bail!("SADL expects at least two CPU F32/F64 observations")
    }
    x.to_dtype(DType::F64)?.contiguous()?.reshape((v * n, d))
}

struct Stats {
    centered: Tensor,
    excitation: Tensor,
    regularized: Tensor,
}

impl Stats {
    fn new(x: &Tensor) -> Result<Self> {
        let flat = flatten(x)?;
        let (n, d) = flat.dims2()?;
        let centered = flat.broadcast_sub(&flat.mean_keepdim(0)?)?;
        let cov = (centered.t()?.matmul(&centered)? / n as f64)?;
        let eye = Tensor::eye(d, DType::F64, &Device::Cpu)?;
        // Excitation is normalized by uncentered energy, not variance.
        let energy = flat.sqr()?.mean_all()?.maximum(EPS)?;
        let scaled = (cov.broadcast_div(&energy)? * SNR)?;
        let excitation = (logdet((&eye + scaled)?)? / (d as f64 * SNR.ln_1p()))?.clamp(0., 1.)?;
        // Crucially the relative ridge scale stays on H's gradient path.
        let ridge = (centered.sqr()?.mean_all()?.maximum(EPS)? * RIDGE)?;
        let regularized = (&cov + eye.broadcast_mul(&ridge)?)?;
        Ok(Self {
            centered,
            excitation,
            regularized,
        })
    }

    fn transmission(&self, z: &Self) -> Result<Tensor> {
        let (n, d) = self.centered.dims2()?;
        let m = d.min(z.centered.dim(1)?);
        let cross = (self.centered.t()?.matmul(&z.centered)? / n as f64)?;
        // A and B are the two regularized covariances. B is detached.
        // log det(I + snr K K^T) = log det(A + snr C B^-1 C^T) - log det(A)
        // for the whitened cross-covariance K. This avoids an SVD in backward.
        let b_inv = inverse_transpose(&z.regularized)?;
        let extra = (cross.matmul(&b_inv)?.matmul(&cross.t()?)? * SNR)?;
        let a = &self.regularized;
        let diff = (logdet((a + extra)?)? - logdet(a.clone())?)?;
        (diff / (m as f64 * SNR.ln_1p()))?.clamp(0., 1.)
    }
}

/// Compute the unweighted SADL term for any calibrated endpoint regularizer.
/// Supply unweighted D(Z) and D(0) for the same population and configuration.
pub fn supply(h: &Tensor, z: &Tensor, d_z: &Tensor, d_zero: &Tensor) -> Result<Supply> {
    let (v, n, _) = h.dims3()?;
    let (vz, nz, _) = z.dims3()?;
    if (v, n) != (vz, nz) || h.dtype() != z.dtype() {
        candle_core::bail!("unaligned SADL representations")
    }
    let scalar = |x: &Tensor| x.detach().to_dtype(DType::F64)?.to_scalar::<f64>();
    let (value, reference) = (scalar(d_z)?, scalar(d_zero)?);
    if !value.is_finite() || value < 0. || !reference.is_finite() || reference <= EPS {
        candle_core::bail!("SADL requires finite D(Z) >= 0 and D(0) > epsilon")
    }
    let input = Stats::new(h)?;
    let output = Stats::new(&z.detach())?;
    let transfer = input.transmission(&output)?;
    let q_reg = (1. - value / reference).clamp(0., 1.);
    let q_exc = scalar(&output.excitation)?;
    // The released code adds epsilon only inside the two logs.
    let demand = q_reg.sqrt() * q_exc.sqrt();
    let capacity = input.excitation.minimum(&transfer)?;
    let gap = (capacity + EPS)?
        .log()?
        .affine(-1., (demand + EPS).ln())?
        .relu()?;
    Ok(Supply {
        penalty: gap.sqr()?.to_dtype(h.dtype())?,
        q_reg,
        q_exc,
        demand,
        k_exc: scalar(&input.excitation)?,
        k_tr: scalar(&transfer)?,
    })
}

impl Sadl {
    /// LeJEPA's original weighted objective plus weight * S. Fixed directions
    /// are useful for comparing two models with the same stochastic inputs.
    pub fn loss(
        self,
        h: &Tensor,
        z: &Tensor,
        reg: SigReg,
        directions: &Tensor,
        lambda: f64,
    ) -> Result<Loss> {
        if !self.weight.is_finite() || self.weight < 0. {
            candle_core::bail!("invalid SADL weight")
        }
        let base = reg.loss(z, directions, lambda)?;
        let reference = reg.statistic(&z.zeros_like()?, directions)?;
        let supply = supply(h, z, &base.regularization, &reference)?;
        let total = (&base.total + (&supply.penalty * self.weight)?)?;
        Ok(Loss {
            total,
            base,
            supply,
        })
    }
}

impl LeJepa {
    /// Sample directions once for this batch and reuse them for D(0).
    pub fn forward_sadl(
        &self,
        views: &[Tensor],
        reg: SigReg,
        lambda: f64,
        sadl: Sadl,
    ) -> Result<Loss> {
        let (h, z) = self.representations(views)?;
        let directions = reg.directions(z.dim(2)?, z.device())?;
        sadl.loss(&h, &z, reg, &directions, lambda)
    }
}

/// Entropy effective rank of the centered covariance (not singular values
/// of the feature matrix). By convention a constant population has rank 0.
pub fn effective_rank(x: &Tensor) -> Result<f64> {
    let flat = flatten(&x.detach())?;
    let (n, d) = flat.dims2()?;
    let mut mat = DMatrix::from_row_slice(n, d, &flat.flatten_all()?.to_vec1::<f64>()?);
    if !mat.iter().all(|v| v.is_finite()) {
        candle_core::bail!("non-finite data in effective rank")
    }
    // Rank is scale invariant. Rescale before centering and squaring so
    // finite inputs near the limits of F64 do not overflow or underflow.
    let scale = mat.amax();
    if scale == 0. {
        return Ok(0.);
    }
    mat.apply(|v| *v /= scale);
    for mut col in mat.column_iter_mut() {
        let origin = col[0];
        col.add_scalar_mut(-origin);
        let avg = col.mean();
        col.add_scalar_mut(-avg);
    }
    let gram = if d <= n {
        mat.transpose() * mat
    } else {
        &mat * mat.transpose()
    };
    let trace = gram.trace();
    if trace == 0. {
        return Ok(0.);
    }
    let spectrum = (gram / trace).symmetric_eigenvalues();
    let entropy: f64 = spectrum
        .iter()
        .copied()
        .filter(|&p| p > 0.)
        .map(|p| -p * p.ln())
        .sum();
    Ok(entropy.exp())
}
