//! LeJEPA as in galilai-group/lejepa MINIMAL.md. The projections are
//! shared between views. No teacher or stop-gradient on the embeddings.
use crate::ijepa::{VisionConfig, VisionEncoder};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder};

#[derive(Debug, Clone, Copy)]
pub struct SigReg {
    pub knots: usize,
    pub slices: usize,
}

impl Default for SigReg {
    fn default() -> Self {
        Self {
            knots: 17,
            slices: 256,
        }
    }
}

impl SigReg {
    /// Return a fresh set of Gaussian projections. Normalization is applied
    /// inside the loss, including when fixed directions are supplied.
    pub fn directions(self, width: usize, dev: &Device) -> Result<Tensor> {
        if self.slices == 0 || width == 0 {
            candle_core::bail!("empty projection matrix")
        }
        Tensor::randn(0f32, 1f32, (width, self.slices), dev)
    }

    /// Input [views, samples, features], directions [features, slices].
    /// Use the even symmetry of the characteristic-function error on [-3,3].
    pub fn statistic(self, z: &Tensor, directions: &Tensor) -> Result<Tensor> {
        let (v, n, d) = z.dims3()?;
        if v == 0
            || n < 2
            || d == 0
            || self.knots < 2
            || self.slices == 0
            || directions.dims2()? != (d, self.slices)
            || !matches!(z.dtype(), DType::F32 | DType::F64)
        {
            candle_core::bail!("invalid SIGReg samples, quadrature or directions")
        }
        let a = directions.detach().to_dtype(z.dtype())?;
        let lengths = a.sqr()?.sum_keepdim(0)?.sqrt()?;
        let norms = lengths
            .to_dtype(DType::F64)?
            .flatten_all()?
            .to_vec1::<f64>()?;
        if norms.iter().any(|&x| !x.is_finite() || x <= 0.) {
            candle_core::bail!("invalid projection direction")
        }
        let unit = a.broadcast_div(&lengths)?;
        let p = z
            .contiguous()?
            .reshape((v * n, d))?
            .matmul(&unit)?
            .reshape((v, n, self.slices))?;
        let dt = 3. / (self.knots - 1) as f64;
        let mut total = Tensor::zeros((), z.dtype(), z.device())?;
        // At t=0 both the empirical and target characteristic functions are 1.
        for k in 1..self.knots {
            let t = dt * k as f64;
            let phi = (-0.5 * t * t).exp();
            let w = if k + 1 == self.knots { dt } else { 2. * dt };
            let angle = (&p * t)?;
            let real = (angle.cos()?.mean(1)? - phi)?;
            let imag = angle.sin()?.mean(1)?;
            let err = (real.sqr()? + imag.sqr()?)?.mean_all()?;
            total = (&total + (err * (w * phi * n as f64))?)?;
        }
        Ok(total)
    }

    pub fn loss(self, z: &Tensor, directions: &Tensor, lambda: f64) -> Result<Loss> {
        if z.dims3()?.0 < 2 || !(0.0..=1.0).contains(&lambda) {
            candle_core::bail!("expected >= 2 views and lambda in [0,1]")
        }
        let regularization = self.statistic(z, directions)?;
        let invariance = z.broadcast_sub(&z.mean_keepdim(0)?)?.sqr()?.mean_all()?;
        let total = ((&invariance * (1. - lambda))? + (&regularization * lambda)?)?;
        Ok(Loss {
            total,
            invariance,
            regularization,
        })
    }
}

pub struct Loss {
    pub total: Tensor,
    pub invariance: Tensor,
    pub regularization: Tensor,
}

/// A shared ViT and a two-layer projector. Alternative backbones can call
/// SigReg::loss directly with their own multi-view latent tensor.
pub struct LeJepa {
    pub encoder: VisionEncoder,
    first: Linear,
    last: Linear,
}

impl LeJepa {
    pub fn new(cfg: VisionConfig, projection: usize, vb: VarBuilder<'_>) -> Result<Self> {
        if projection == 0 {
            candle_core::bail!("empty projection")
        }
        let d = cfg.transformer.width;
        Ok(Self {
            encoder: VisionEncoder::new(cfg, vb.pp("vision"))?,
            first: linear(d, d, vb.pp("first"))?,
            last: linear(d, projection, vb.pp("last"))?,
        })
    }
    /// Pool a single image batch and project the same readout.
    pub fn encode_view(&self, view: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = self.encoder.forward(view)?.mean(1)?;
        let z = self.last.forward(&self.first.forward(&h)?.gelu_erf()?)?;
        Ok((h, z))
    }

    fn encode_views(&self, views: &[Tensor]) -> Result<Vec<(Tensor, Tensor)>> {
        if views.len() < 2 {
            candle_core::bail!("at least two augmented views required")
        }
        views.iter().map(|view| self.encode_view(view)).collect()
    }

    /// Returns H before projection and Z after projection, both [views, samples, features].
    pub fn representations(&self, views: &[Tensor]) -> Result<(Tensor, Tensor)> {
        let (h, z): (Vec<_>, Vec<_>) = self.encode_views(views)?.into_iter().unzip();
        Ok((Tensor::stack(&h, 0)?, Tensor::stack(&z, 0)?))
    }

    pub fn project(&self, views: &[Tensor]) -> Result<Tensor> {
        let z: Vec<_> = self
            .encode_views(views)?
            .into_iter()
            .map(|(_, z)| z)
            .collect();
        Tensor::stack(&z, 0)
    }
    pub fn forward(&self, views: &[Tensor], reg: SigReg, lambda: f64) -> Result<Loss> {
        let z = self.project(views)?;
        reg.loss(&z, &reg.directions(z.dim(2)?, z.device())?, lambda)
    }
}
