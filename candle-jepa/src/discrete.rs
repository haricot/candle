//! Discrete-JEPA. Global semantic tokens use vector quantization, local
//! patch tokens stay continuous. Codebook updates are explicit, after backward.
use crate::{
    ijepa::{Pair, RegionPredictor, VisionConfig},
    transformer::{learned, Transformer},
    PatchMask, TransformerConfig,
};
use candle_core::{DType, Result, Tensor};
use candle_nn::{VarBuilder, VarMap};

pub struct Codebook {
    entries: Tensor,
    counts: Tensor,
    sums: Tensor,
}

pub struct Quantized {
    /// Nearest prototype per semantic token, [batch, slots].
    pub codes: Tensor,
    /// Forward values are prototypes. The input receives the straight-through gradient.
    pub vectors: Tensor,
    pub commitment: Tensor,
}

impl Codebook {
    pub fn new(entries: &Tensor) -> Result<Self> {
        let (k, d) = entries.dims2()?;
        if k < 2 || d == 0 || entries.dtype() != DType::F32 {
            candle_core::bail!("expected an F32 codebook [K>=2,D>0]")
        }
        let entries = entries.detach().copy()?;
        let counts = Tensor::zeros((k, 1), DType::F32, entries.device())?;
        let sums = entries.zeros_like()?;
        Ok(Self {
            entries,
            counts,
            sums,
        })
    }

    pub fn entries(&self) -> &Tensor {
        &self.entries
    }

    fn nearest(&self, flat: &Tensor) -> Result<Tensor> {
        // The input squared norm is constant across the K alternatives.
        let z = flat.detach();
        let k2 = self.entries.sqr()?.sum(1)?;
        let costs = (z.matmul(&self.entries.t()?)? * -2.)?.broadcast_add(&k2)?;
        costs.argmin(1)
    }

    pub fn quantize(&self, z: &Tensor) -> Result<Quantized> {
        let (b, s, d) = z.dims3()?;
        if b == 0 || s == 0 || d != self.entries.dim(1)? {
            candle_core::bail!("invalid semantic tensor")
        }
        let ids = self.nearest(&z.contiguous()?.reshape((b * s, d))?)?;
        let q = self.entries.index_select(&ids, 0)?.reshape((b, s, d))?;
        let commitment = (z - &q)?.sqr()?.mean_all()?;
        let vectors = (&q + (z - z.detach())?)?;
        Ok(Quantized {
            vectors,
            commitment,
            codes: ids.reshape((b, s))?,
        })
    }

    /// Update sufficient statistics, preserving unused prototypes exactly.
    pub fn update(&mut self, z: &Tensor, decay: f64) -> Result<()> {
        let (b, s, d) = z.dims3()?;
        if !(0.0..1.0).contains(&decay) || b == 0 || s == 0 || d != self.entries.dim(1)? {
            candle_core::bail!("invalid EMA input or decay")
        }
        let x = z.detach().contiguous()?.reshape((b * s, d))?;
        let ids = self.nearest(&x)?;
        let ones = Tensor::ones((b * s, 1), DType::F32, x.device())?.contiguous()?;
        let counts = self.counts.zeros_like()?.index_add(&ids, &ones, 0)?;
        let sums = self.sums.zeros_like()?.index_add(&ids, &x, 0)?;
        let mix = |old: &Tensor, new: &Tensor| (old * decay)? + (new * (1. - decay))?;
        let next_counts = mix(&self.counts, &counts)?;
        let next_sums = mix(&self.sums, &sums)?;
        let updated = next_sums.broadcast_div(&next_counts.maximum(1e-30f64)?)?;
        let active = counts.gt(0f64)?.broadcast_as(self.entries.shape())?;
        self.entries = active.where_cond(&updated, &self.entries)?;
        self.sums = next_sums;
        self.counts = next_counts;
        Ok(())
    }
}

pub struct DiscreteJepa {
    pub params: VarMap,
    pair: Pair,
    slots: usize,
    book: Codebook,
    semantic_to_patch: RegionPredictor,
    patch_to_patch: RegionPredictor,
    semantic_queries: Tensor,
    patch_to_semantic: Transformer,
}

pub struct DiscreteLoss {
    pub semantic_to_patch: Tensor,
    pub patch_to_semantic: Tensor,
    pub patch_to_patch: Tensor,
    pub commitment: Tensor,
    pub online_codes: Tensor,
    pub target_codes: Tensor,
    observations: Tensor,
}

impl DiscreteLoss {
    /// Weights in S2P, P2S, P2P, commitment order.
    pub fn total(&self, weights: [f64; 4]) -> Result<Tensor> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.) || weights.iter().all(|w| *w == 0.) {
            candle_core::bail!("invalid loss weights")
        }
        let [a, b, c, d] = weights;
        let global = ((&self.semantic_to_patch * a)? + (&self.patch_to_semantic * b)?)?;
        let local = ((&self.patch_to_patch * c)? + (&self.commitment * d)?)?;
        global + local
    }
}

impl DiscreteJepa {
    pub fn new(
        image: VisionConfig,
        predictor: TransformerConfig,
        slots: usize,
        book: Codebook,
    ) -> Result<Self> {
        let width = image.transformer.width;
        if slots == 0 || book.entries.dim(1)? != width {
            candle_core::bail!("codebook width or semantic slot count invalid")
        }
        let dev = book.entries.device();
        let params = VarMap::new();
        let pair = Pair::new(image, slots, &params, dev)?;
        let vb = VarBuilder::from_varmap(&params, DType::F32, dev);
        let semantic_to_patch = RegionPredictor::new(image, predictor, vb.pp("s2p"))?;
        let patch_to_patch = RegionPredictor::new(image, predictor, vb.pp("p2p"))?;
        let semantic_queries = learned((1, slots, width), "semantic_queries", &vb)?;
        let patch_to_semantic =
            Transformer::new(TransformerConfig { width, ..predictor }, vb.pp("p2s"))?;
        Ok(Self {
            params,
            pair,
            slots,
            book,
            semantic_to_patch,
            patch_to_patch,
            semantic_queries,
            patch_to_semantic,
        })
    }
    /// Refresh the teacher after replacing online parameters, e.g. after initialization.
    pub fn sync_target(&mut self) -> Result<()> {
        self.pair.update(0.)
    }

    pub fn codebook(&self) -> &Codebook {
        &self.book
    }

    /// Encode full images without any update or reconstruction.
    pub fn tokenize(&self, x: &Tensor) -> Result<Tensor> {
        let z = self
            .pair
            .teacher
            .forward(&x.detach())?
            .narrow(1, 0, self.slots)?;
        Ok(self.book.quantize(&z)?.codes)
    }
    pub fn forward(&self, x: &Tensor, mask: &PatchMask) -> Result<DiscreteLoss> {
        let n = self.slots;
        let online = self.pair.online.visible(x, mask)?;
        let target = self.pair.teacher.forward(&x.detach())?;
        let s = online.narrow(1, 0, n)?;
        let s_ref = target.narrow(1, 0, n)?;
        let q = self.book.quantize(&s)?;
        let t = self.book.quantize(&s_ref)?;
        let patches = online.narrow(1, n, mask.visible_count())?.contiguous()?;
        let expected = mask.targets(&target.narrow(1, n, target.dim(1)? - n)?)?;
        let s2p = self.semantic_to_patch.predict(&q.vectors, mask, false)?;
        let p2p = self.patch_to_patch.forward(&patches, mask)?;
        let queries = self.semantic_queries.broadcast_as(s.shape())?;
        let p2s = self
            .patch_to_semantic
            .forward(&Tensor::cat(&[queries, patches], 1)?)?
            .narrow(1, 0, n)?;
        // Eq. 9 uses the continuous teacher semantics, not integer code IDs.
        let mse = |a: &Tensor, b: &Tensor| (a - b)?.sqr()?.mean_all();
        Ok(DiscreteLoss {
            semantic_to_patch: mse(&s2p, &expected)?,
            patch_to_semantic: mse(&p2s, &s_ref)?,
            patch_to_patch: mse(&p2p, &expected)?,
            commitment: q.commitment,
            online_codes: q.codes,
            target_codes: t.codes,
            observations: Tensor::cat(&[s.detach(), s_ref.detach()], 0)?,
        })
    }

    /// Call once after the optimizer step, never during evaluation.
    pub fn update(
        &mut self,
        step: &DiscreteLoss,
        teacher_decay: f64,
        code_decay: f64,
    ) -> Result<()> {
        if !(0.0..=1.0).contains(&teacher_decay) {
            candle_core::bail!("invalid teacher decay")
        }
        self.book.update(&step.observations, code_decay)?;
        self.pair.update(teacher_decay)
    }
}
