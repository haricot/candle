//! LeWM objective and shared state/action predictor from zju3dv/SADL at
//! 45dc31a0 (src/model/shared_model.py, module.py and src/engine.py).
//! See SADL-LICENSE and LEWM-LICENSE. All sequences are batch-major.
//! Action t takes frame t to t+1. Inference uses frozen BatchNorm statistics.
use crate::{
    ijepa::{VisionConfig, VisionEncoder},
    lejepa::SigReg,
    sadl::{self, Sadl, Supply},
    transformer::{learned, Transformer},
    TransformerConfig,
};
use candle_core::{DType, Result, Tensor};
use candle_nn::{batch_norm, linear, BatchNorm, Linear, Module, ModuleT, VarBuilder};

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub vision: VisionConfig,
    pub predictor: TransformerConfig,
    pub projector_hidden: usize,
    /// Number of scalars per transition, including any stacked controls.
    pub action_dim: usize,
    pub history: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Objective {
    pub sigreg: SigReg,
    pub sigreg_weight: f64,
    pub sadl: Option<Sadl>,
}

impl Default for Objective {
    fn default() -> Self {
        Self {
            sigreg: SigReg {
                knots: 17,
                slices: 1024,
            },
            sigreg_weight: 0.015,
            sadl: Some(Sadl::default()),
        }
    }
}

pub struct Loss {
    pub total: Tensor,
    pub prediction: Tensor,
    pub regularization: Tensor,
    pub supply: Option<Supply>,
}

struct Projector {
    up: Linear,
    norm: BatchNorm,
    down: Linear,
}

impl Projector {
    fn new(input: usize, hidden: usize, out: usize, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            up: linear(input, hidden, vb.pp("up"))?,
            norm: batch_norm(hidden, 1e-5, vb.pp("bn"))?,
            down: linear(hidden, out, vb.pp("down"))?,
        })
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let y = self.norm.forward_t(&self.up.forward(x)?, train)?;
        self.down.forward(&y.gelu_erf()?)
    }
}

/// SharedPredictor with the transformer's two modalities interleaved by time.
/// This is equivalent to the reference prefix attention without a loop over queries.
struct Dynamics {
    smooth: Linear,
    up: Linear,
    down: Linear,
    position: Tensor,
    modality: Tensor,
    net: Transformer,
    output: Linear,
    projector: Projector,
}

impl Dynamics {
    fn new(cfg: Config, vb: VarBuilder<'_>) -> Result<Self> {
        let a = cfg.action_dim;
        let d = cfg.predictor.width;
        let action = vb.pp("action");
        Ok(Self {
            // A kernel-size-one Conv1d is a per-step linear map.
            smooth: linear(a, a, action.pp("smooth"))?,
            up: linear(a, 4 * d, action.pp("up"))?,
            down: linear(4 * d, d, action.pp("down"))?,
            position: learned((1, cfg.history, d), "position", &vb)?,
            modality: learned((2, 1, d), "modality", &vb)?,
            net: Transformer::with_eps(cfg.predictor, 1e-5, vb.pp("core"))?,
            output: linear(d, d, vb.pp("output"))?,
            projector: Projector::new(d, cfg.projector_hidden, d, vb.pp("pred_proj"))?,
        })
    }

    fn forward(&self, z: &Tensor, actions: &Tensor, train: bool) -> Result<Tensor> {
        let (b, t, d) = z.dims3()?;
        let n = t.min(self.position.dim(1)?);
        let count = t - n + 1;
        // Batch all history windows before pred_proj BatchNorm, as in the
        // reference. Keep every output from window zero and only new steps later.
        let windows = |x: &Tensor| -> Result<Tensor> {
            let parts = (0..count)
                .map(|i| x.narrow(1, i, n))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&parts, 0)
        };
        let a = self.smooth.forward(&actions.contiguous()?)?;
        let a = self.down.forward(&self.up.forward(&a)?.silu()?)?;
        let pos = self.position.narrow(1, 0, n)?;
        let state = windows(z)?
            .broadcast_add(&pos)?
            .broadcast_add(&self.modality.get(0)?)?;
        let act = windows(&a)?
            .broadcast_add(&pos)?
            .broadcast_add(&self.modality.get(1)?)?;
        let x = Tensor::stack(&[state, act], 2)?.reshape((count * b, 2 * n, d))?;
        // Both tokens at t can see the action at t and neither can see t+1.
        let mask: Vec<f32> = (0..2 * n)
            .flat_map(|i| {
                (0..2 * n).map(move |j| {
                    if j / 2 <= i / 2 {
                        0.
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (2 * n, 2 * n), x.device())?;
        let y = self
            .net
            .forward_masked(&x, Some(&mask))?
            .reshape((count * b, n, 2, d))?;
        let states = y
            .narrow(2, 0, 1)?
            .contiguous()?
            .reshape((count * b * n, d))?;
        let out = self
            .projector
            .forward(&self.output.forward(&states)?, train)?
            .reshape((count * b, n, d))?;
        let mut parts = vec![out.narrow(0, 0, b)?];
        for i in 1..count {
            parts.push(out.narrow(0, i * b, b)?.narrow(1, n - 1, 1)?);
        }
        Tensor::cat(&parts, 1)
    }
}

pub struct LeWM {
    config: Config,
    encoder: VisionEncoder,
    projector: Projector,
    dynamics: Dynamics,
}

impl LeWM {
    pub fn new(cfg: Config, vb: VarBuilder<'_>) -> Result<Self> {
        cfg.vision.grid()?;
        cfg.predictor.validate()?;
        let d = cfg.predictor.width;
        if cfg.history == 0
            || cfg.action_dim == 0
            || cfg.projector_hidden == 0
            || d.checked_mul(4).is_none()
            || cfg.history.checked_mul(d).is_none()
            || !vb.device().is_cpu()
            || vb.dtype() != DType::F32
        {
            candle_core::bail!("LeWM requires positive dimensions and CPU F32")
        }
        Ok(Self {
            config: cfg,
            encoder: VisionEncoder::build(cfg.vision, 1, vb.pp("vision"))?,
            projector: Projector::new(
                cfg.vision.transformer.width,
                cfg.projector_hidden,
                d,
                vb.pp("projector"),
            )?,
            dynamics: Dynamics::new(cfg, vb.pp("dynamics"))?,
        })
    }

    fn visual(&self, frames: &Tensor, train: bool) -> Result<(Tensor, Tensor)> {
        let (b, t, c, h, w) = frames.dims5()?;
        if b == 0 || t == 0 {
            candle_core::bail!("empty LeWM observation sequence")
        }
        let x = frames.contiguous()?.reshape((b * t, c, h, w))?;
        let cls = self
            .encoder
            .forward(&x)?
            .narrow(1, 0, 1)?
            .contiguous()?
            .squeeze(1)?;
        let z = self.projector.forward(&cls, train)?;
        Ok((cls.reshape((b, t, ()))?, z.reshape((b, t, ()))?))
    }

    /// Encode [batch, frames, channels, height, width] to (H, Z) in evaluation mode.
    pub fn encode(&self, frames: &Tensor) -> Result<(Tensor, Tensor)> {
        self.visual(frames, false)
    }

    fn check_actions(&self, actions: &Tensor, b: usize, t: usize) -> Result<()> {
        if actions.dims3()? != (b, t, self.config.action_dim)
            || actions.dtype() != DType::F32
            || !actions.device().is_cpu()
            || !actions
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|a| a.is_finite())
        {
            candle_core::bail!("expected finite actions [batch, transitions, action_dim]")
        }
        Ok(())
    }

    /// One prediction per supplied state and aligned action. Uses real history.
    pub fn predict(&self, z: &Tensor, actions: &Tensor) -> Result<Tensor> {
        let (b, t, d) = z.dims3()?;
        if b == 0 || t == 0 || d != self.config.predictor.width {
            candle_core::bail!("invalid LeWM state sequence")
        }
        self.check_actions(actions, b, t)?;
        self.dynamics.forward(z, actions, false)
    }

    /// Given K observed latents and K-1+F actions, return only the F future
    /// latents. After the last observation every new input is a prediction.
    pub fn rollout(&self, observed: &Tensor, actions: &Tensor) -> Result<Tensor> {
        let (b, k, d) = observed.dims3()?;
        let t = actions.dim(1)?;
        if b == 0 || k == 0 || t < k || d != self.config.predictor.width {
            candle_core::bail!("expected at least one observation and one future action")
        }
        self.check_actions(actions, b, t)?;
        let past = self.config.history;
        let mut ctx = observed.narrow(1, k.saturating_sub(past), k.min(past))?;
        let mut future = Vec::new();
        for i in k - 1..t {
            let n = ctx.dim(1)?;
            let act = actions.narrow(1, i + 1 - n, n)?;
            let y = self
                .dynamics
                .forward(&ctx, &act, false)?
                .narrow(1, n - 1, 1)?;
            future.push(y.clone());
            let keep = n.min(past - 1);
            ctx = if keep == 0 {
                y
            } else {
                Tensor::cat(&[ctx.narrow(1, n - keep, keep)?, y], 1)?
            };
        }
        Tensor::cat(&future, 1)
    }

    /// Training step on B videos of length T with exactly T-1 controls each.
    /// Both sides of the temporal MSE receive gradients. Only the SADL branch
    /// detaches Z. The training BatchNorm statistics are updated here.
    pub fn loss(
        &self,
        frames: &Tensor,
        actions: &Tensor,
        objective: Objective,
        directions: &Tensor,
    ) -> Result<Loss> {
        let (b, t, _, _, _) = frames.dims5()?;
        let cfg = objective.sigreg;
        if b < 2
            || t < 2
            || cfg.knots < 2
            || cfg.slices == 0
            || directions.dims2()? != (self.config.predictor.width, cfg.slices)
            || !objective.sigreg_weight.is_finite()
            || objective.sigreg_weight < 0.
            || objective
                .sadl
                .is_some_and(|s| !s.weight.is_finite() || s.weight < 0.)
        {
            candle_core::bail!("invalid LeWM batch, projections or objective")
        }
        self.check_actions(actions, b, t - 1)?;
        let (h, z) = self.visual(frames, true)?;
        let pred = self
            .dynamics
            .forward(&z.narrow(1, 0, t - 1)?, actions, true)?;
        let prediction = (&pred - z.narrow(1, 1, t - 1)?)?.sqr()?.mean_all()?;
        // SIGReg samples the batch at each time, never a flattened video.
        let time_z = z.transpose(0, 1)?;
        let regularization = cfg.statistic(&time_z, directions)?;
        let mut total = (&prediction + (&regularization * objective.sigreg_weight)?)?;
        let supply = if let Some(s) = objective.sadl {
            let reference = cfg.statistic(&time_z.zeros_like()?, directions)?;
            let term = sadl::supply(&h.transpose(0, 1)?, &time_z, &regularization, &reference)?;
            total = (total + (&term.penalty * s.weight)?)?;
            Some(term)
        } else {
            None
        };
        Ok(Loss {
            total,
            prediction,
            regularization,
            supply,
        })
    }
}
