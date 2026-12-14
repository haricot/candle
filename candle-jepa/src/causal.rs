//! Causal-JEPA over aligned object slots [batch,time,objects,width].
//! Frame zero identifies each object. Only masked history and the future are scored.
use crate::{
    transformer::{learned, Transformer},
    TransformerConfig,
};
use candle_core::{Result, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder};

pub struct CausalJepa {
    history: usize,
    horizon: usize,
    width: usize,
    time: Tensor,
    mask: Tensor,
    identity: Linear,
    net: Transformer,
    out: Linear,
}

pub struct Loss {
    pub masked_history: Tensor,
    pub future: Tensor,
    pub total: Tensor,
}

impl CausalJepa {
    pub fn new(
        history: usize,
        horizon: usize,
        cfg: TransformerConfig,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        cfg.validate()?;
        let width = cfg.width;
        if history < 2 || horizon == 0 || history.checked_add(horizon).is_none() {
            candle_core::bail!("need an anchor, at least one history step, and a future")
        }
        Ok(Self {
            history,
            horizon,
            width,
            time: learned((1, history + horizon, 1, width), "time", &vb)?,
            mask: learned((1, 1, 1, width), "mask", &vb)?,
            identity: linear(width, width, vb.pp("identity"))?,
            net: Transformer::new(cfg, vb.pp("transformer"))?,
            out: linear(width, width, vb.pp("out"))?,
        })
    }

    /// The same slots are masked in each example and at every time after t=0.
    /// No ground-truth future tensor is accepted by the predictor.
    pub fn predict(&self, history: &Tensor, masked: &[usize]) -> Result<Tensor> {
        let (b, h, s, d) = history.dims4()?;
        if b == 0 || s < 2 || h != self.history || d != self.width || masked.len() >= s {
            candle_core::bail!("invalid history shape or no visible objects")
        }
        let mut flags = vec![0u8; s];
        for &i in masked {
            if i >= s || std::mem::replace(&mut flags[i], 1) != 0 {
                candle_core::bail!("invalid or repeated slot {i}")
            }
        }
        let x = history.detach();
        let initial = x.narrow(1, 0, 1)?.contiguous()?;
        let queries = self.identity.forward(&initial)?.broadcast_add(&self.mask)?;
        let observed = x.narrow(1, 1, h - 1)?.contiguous()?;
        let cond = Tensor::from_vec(flags, (1, 1, s, 1), x.device())?
            .broadcast_as(observed.shape())?
            .contiguous()?;
        let hidden = queries.broadcast_as(observed.shape())?.contiguous()?;
        let past = cond.where_cond(&hidden, &observed)?;
        let future = queries.broadcast_as((b, self.horizon, s, d))?;
        let tokens = Tensor::cat(&[initial, past, future], 1)?.broadcast_add(&self.time)?;
        let seq = (h + self.horizon) * s;
        let y = self.net.forward(&tokens.reshape((b, seq, d))?)?;
        self.out.forward(&y)?.reshape((b, h + self.horizon, s, d))
    }

    /// Unmasked inference returns only the forecast.
    pub fn forecast(&self, history: &Tensor) -> Result<Tensor> {
        self.predict(history, &[])?
            .narrow(1, self.history, self.horizon)
    }

    pub fn loss(&self, history: &Tensor, future: &Tensor, masked: &[usize]) -> Result<Loss> {
        let (b, h, s, d) = history.dims4()?;
        if future.dims4()? != (b, self.horizon, s, d) {
            candle_core::bail!("future shape mismatch")
        }
        let y = self.predict(history, masked)?;
        let predicted = y.narrow(1, h, self.horizon)?;
        let future = (&predicted - future.detach())?.sqr()?.mean_all()?;
        let masked_history = if masked.is_empty() {
            future.zeros_like()?
        } else {
            let ids = Tensor::from_vec(
                masked.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                masked.len(),
                y.device(),
            )?;
            let select = |x: &Tensor| x.narrow(1, 1, h - 1)?.contiguous()?.index_select(&ids, 2);
            (select(&y)? - select(&history.detach())?)?
                .sqr()?
                .mean_all()?
        };
        Ok(Loss {
            total: (&masked_history + &future)?,
            masked_history,
            future,
        })
    }
}
