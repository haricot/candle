//! I-JEPA vision transformer, prediction in patch space and momentum target.
use crate::{
    transformer::{learned, Transformer},
    PatchMask, TransformerConfig,
};
use candle_core::{DType, Device, Result, Tensor, Var, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap};

#[derive(Debug, Clone, Copy)]
pub struct VisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub transformer: TransformerConfig,
}

impl VisionConfig {
    pub const VIT_H14: Self = Self {
        image_size: 224,
        patch_size: 14,
        channels: 3,
        transformer: TransformerConfig {
            width: 1280,
            heads: 16,
            depth: 32,
            mlp: 5120,
        },
    };
    pub fn grid(self) -> Result<usize> {
        self.transformer.validate()?;
        if self.image_size == 0
            || self.patch_size == 0
            || self.channels == 0
            || !self.image_size.is_multiple_of(self.patch_size)
            || !self.transformer.width.is_multiple_of(4)
        {
            candle_core::bail!("invalid vision configuration {self:?}")
        }
        let g = self.image_size / self.patch_size;
        if self
            .image_size
            .checked_mul(self.image_size)
            .and_then(|n| n.checked_mul(self.channels))
            .and_then(|n| n.checked_mul(self.transformer.width))
            .is_none()
        {
            candle_core::bail!("image dimensions overflow")
        }
        Ok(g)
    }
}

fn positions(grid: usize, d: usize, dev: &Device) -> Result<Tensor> {
    if d == 0 || !d.is_multiple_of(4) {
        candle_core::bail!("2D sinusoidal width must be divisible by 4")
    }
    let q = d / 4;
    let mut values = Vec::with_capacity(grid * grid * d);
    for y in 0..grid {
        for x in 0..grid {
            for coord in [x, y] {
                for cosine in [false, true] {
                    for i in 0..q {
                        let angle = coord as f64 / 10000f64.powf(i as f64 / q as f64);
                        values.push(if cosine { angle.cos() } else { angle.sin() } as f32);
                    }
                }
            }
        }
    }
    Tensor::from_vec(values, (1, grid * grid, d), dev)
}

pub struct VisionEncoder {
    cfg: VisionConfig,
    weight: Tensor,
    bias: Tensor,
    pos: Tensor,
    semantic: Option<Tensor>,
    net: Transformer,
}

impl VisionEncoder {
    /// Input is normalized BCHW, output is [batch, patches, width], without CLS.
    pub fn new(cfg: VisionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Self::build(cfg, 0, vb)
    }

    /// Require the checkpoint's own positions when importing a Transformers IJepaModel.
    pub fn from_hf(cfg: VisionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let vb = if vb.contains_tensor("ijepa.embeddings.position_embeddings") {
            vb.pp("ijepa")
        } else {
            vb
        };
        if !vb.contains_tensor("embeddings.position_embeddings") {
            candle_core::bail!("missing I-JEPA position embeddings")
        }
        Self::new(cfg, vb)
    }

    pub(crate) fn build(cfg: VisionConfig, semantic: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let grid = cfg.grid()?;
        let (p, d) = (cfg.patch_size, cfg.transformer.width);
        let patch = vb.pp("embeddings.patch_embeddings.projection");
        let weight = patch.get_with_hints(
            (d, cfg.channels, p, p),
            "weight",
            candle_nn::init::DEFAULT_KAIMING_NORMAL,
        )?;
        let bias = patch.get_with_hints(d, "bias", candle_nn::Init::Const(0.))?;
        let name = "embeddings.position_embeddings";
        let pos = if vb.contains_tensor(name) {
            vb.get((1, grid * grid, d), name)?
        } else {
            positions(grid, d, vb.device())?.to_dtype(vb.dtype())?
        };
        let semantic = if semantic > 0 {
            Some(learned((1, semantic, d), "semantic", &vb)?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            weight,
            bias,
            pos,
            semantic,
            net: Transformer::new(cfg.transformer, vb)?,
        })
    }

    fn patchify(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let cfg = self.cfg;
        if b == 0 || (c, h, w) != (cfg.channels, cfg.image_size, cfg.image_size) {
            candle_core::bail!("expected non-empty normalized BCHW image batch matching {cfg:?}")
        }
        let (g, p) = (cfg.grid()?, cfg.patch_size);
        // A non-overlapping patch projection is a matrix multiply in CHW order.
        let patches = x
            .reshape((b, c, g, p, g, p))?
            .permute((0, 2, 4, 1, 3, 5))?
            .contiguous()?
            .reshape((b * g * g, c * p * p))?;
        let x = patches
            .matmul(&self.weight.flatten_from(1)?.t()?)?
            .broadcast_add(&self.bias)?;
        x.reshape((b, g * g, cfg.transformer.width))?
            .broadcast_add(&self.pos)
    }

    pub fn forward(&self, image: &Tensor) -> Result<Tensor> {
        self.encode(image, None)
    }
    pub fn visible(&self, image: &Tensor, mask: &PatchMask) -> Result<Tensor> {
        self.encode(image, Some(mask))
    }

    fn encode(&self, image: &Tensor, mask: Option<&PatchMask>) -> Result<Tensor> {
        let x = self.patchify(image)?;
        // No attention or global normalization before this selection.
        let x = match mask {
            Some(m) => m.visible(&x)?,
            None => x,
        };
        let x = if let Some(s) = &self.semantic {
            let prefix = s.broadcast_as((x.dim(0)?, s.dim(1)?, s.dim(2)?))?;
            Tensor::cat(&[&prefix, &x], 1)?
        } else {
            x
        };
        self.net.forward(&x)
    }
}

/// Keep independent parameter storage and expose only detached views to the teacher.
pub(crate) struct Pair {
    pub online: VisionEncoder,
    pub teacher: VisionEncoder,
    variables: Vec<(Var, Var)>,
}
impl Pair {
    pub fn new(cfg: VisionConfig, semantic: usize, params: &VarMap, dev: &Device) -> Result<Self> {
        let vb = VarBuilder::from_varmap(params, DType::F32, dev).pp("online");
        let online = VisionEncoder::build(cfg, semantic, vb)?;
        let mut variables = vec![];
        let mut frozen = std::collections::HashMap::new();
        for (name, src) in params.data().lock().unwrap().iter() {
            if let Some(key) = name.strip_prefix("online.") {
                let dst = Var::from_tensor(&src.as_detached_tensor())?;
                frozen.insert(key.to_owned(), dst.as_detached_tensor());
                variables.push((src.clone(), dst));
            }
        }
        let teacher = VisionEncoder::build(
            cfg,
            semantic,
            VarBuilder::from_tensors(frozen, DType::F32, dev),
        )?;
        Ok(Self {
            online,
            teacher,
            variables,
        })
    }
    pub fn update(&mut self, decay: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&decay) {
            candle_core::bail!("EMA decay outside [0,1]")
        }
        for (src, dst) in &self.variables {
            dst.set(
                &((dst.as_detached_tensor() * decay)?
                    + (src.as_detached_tensor() * (1. - decay))?)?,
            )?;
        }
        Ok(())
    }
}

/// Position-conditioned transformer predicting only the requested targets.
pub struct RegionPredictor {
    project: Linear,
    pos: Tensor,
    token: Tensor,
    net: Transformer,
    out: Linear,
}

impl RegionPredictor {
    pub fn new(image: VisionConfig, cfg: TransformerConfig, vb: VarBuilder<'_>) -> Result<Self> {
        cfg.validate()?;
        let (e, d) = (image.transformer.width, cfg.width);
        let pos = positions(image.grid()?, d, vb.device())?.to_dtype(vb.dtype())?;
        Ok(Self {
            project: linear(e, d, vb.pp("project"))?,
            pos,
            token: learned((1, 1, d), "mask_token", &vb)?,
            net: Transformer::new(cfg, vb.pp("predictor"))?,
            out: linear(d, e, vb.pp("out"))?,
        })
    }
    pub fn forward(&self, context: &Tensor, mask: &PatchMask) -> Result<Tensor> {
        self.predict(context, mask, true)
    }
    pub(crate) fn predict(
        &self,
        context: &Tensor,
        mask: &PatchMask,
        spatial: bool,
    ) -> Result<Tensor> {
        let (b, n, _) = context.dims3()?;
        if b != mask.batch() || n == 0 || (spatial && n != mask.visible_count()) {
            candle_core::bail!("context and prediction mask disagree")
        }
        let pos = self
            .pos
            .broadcast_as((b, self.pos.dim(1)?, self.pos.dim(2)?))?;
        let mut context = self.project.forward(context)?;
        if spatial {
            context = context.add(&mask.visible(&pos)?)?;
        }
        let queries = mask.targets(&pos)?.broadcast_add(&self.token)?;
        let y = self.net.forward(&Tensor::cat(&[context, queries], 1)?)?;
        self.out
            .forward(&y.narrow(1, n, mask.target_count())?.contiguous()?)
    }
}

pub struct IJepa {
    pub params: VarMap,
    pair: Pair,
    pub predictor: RegionPredictor,
}

pub struct Prediction {
    pub prediction: Tensor,
    pub target: Tensor,
    pub loss: Tensor,
}

impl IJepa {
    pub fn new(image: VisionConfig, predictor: TransformerConfig, dev: &Device) -> Result<Self> {
        let params = VarMap::new();
        let pair = Pair::new(image, 0, &params, dev)?;
        let vb = VarBuilder::from_varmap(&params, DType::F32, dev);
        let predictor = RegionPredictor::new(image, predictor, vb.pp("regions"))?;
        Ok(Self {
            params,
            pair,
            predictor,
        })
    }

    pub fn encoder(&self) -> &VisionEncoder {
        &self.pair.online
    }
    pub fn target_encoder(&self) -> &VisionEncoder {
        &self.pair.teacher
    }
    pub fn update_target(&mut self, decay: f64) -> Result<()> {
        self.pair.update(decay)
    }

    pub fn predict(&self, x: &Tensor, mask: &PatchMask) -> Result<Tensor> {
        self.predictor
            .forward(&self.encoder().visible(x, mask)?, mask)
    }

    pub fn forward(&self, x: &Tensor, mask: &PatchMask) -> Result<Prediction> {
        let prediction = self.predict(x, mask)?;
        let t = mask.targets(&self.target_encoder().forward(&x.detach())?)?;
        let centered = t.broadcast_sub(&t.mean_keepdim(D::Minus1)?)?;
        let scale = (centered.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
        let target = centered.broadcast_div(&scale)?.detach();
        // Smooth L1 with beta = 1.
        let delta = (&prediction - &target)?.abs()?;
        let capped = delta.minimum(1f64)?;
        let loss = ((capped.sqr()? * 0.5)? + (&delta - &capped)?)?.mean_all()?;
        Ok(Prediction {
            prediction,
            target,
            loss,
        })
    }
}
