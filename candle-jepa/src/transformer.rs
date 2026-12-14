//! Shared pre-normalized transformer. All operations have Candle backward kernels.
use candle_core::{Result, Tensor, D};
use candle_nn::{layer_norm, linear, ops, LayerNorm, Linear, Module, VarBuilder};

#[derive(Clone, Copy, Debug)]
pub struct TransformerConfig {
    pub width: usize,
    pub heads: usize,
    pub depth: usize,
    pub mlp: usize,
}

impl TransformerConfig {
    pub fn validate(self) -> Result<()> {
        if self.width == 0
            || self.heads == 0
            || !self.width.is_multiple_of(self.heads)
            || self.depth == 0
            || self.mlp == 0
        {
            candle_core::bail!("invalid transformer configuration {self:?}")
        }
        Ok(())
    }
}

struct Block {
    first: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    second: LayerNorm,
    up: Linear,
    down: Linear,
    heads: usize,
}

// The optimized inference kernel does not record an autograd graph.
fn norm(layer: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    ops::layer_norm_slow(
        x,
        layer.weight(),
        layer.bias().expect("affine layer norm"),
        layer.eps() as f32,
    )
}

impl Block {
    fn new(cfg: TransformerConfig, eps: f64, vb: VarBuilder<'_>) -> Result<Self> {
        let d = cfg.width;
        let attn = vb.pp("attention.attention");
        Ok(Self {
            first: layer_norm(d, eps, vb.pp("layernorm_before"))?,
            q: linear(d, d, attn.pp("query"))?,
            k: linear(d, d, attn.pp("key"))?,
            v: linear(d, d, attn.pp("value"))?,
            out: linear(d, d, vb.pp("attention.output.dense"))?,
            second: layer_norm(d, eps, vb.pp("layernorm_after"))?,
            up: linear(d, cfg.mlp, vb.pp("intermediate.dense"))?,
            down: linear(cfg.mlp, d, vb.pp("output.dense"))?,
            heads: cfg.heads,
        })
    }

    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let h = self.heads;
        let size = d / h;
        let z = norm(&self.first, x)?;
        let split = |layer: &Linear| {
            layer
                .forward(&z)?
                .reshape((b, n, h, size))?
                .transpose(1, 2)?
                .contiguous()
        };
        let (q, k, v) = (split(&self.q)?, split(&self.k)?, split(&self.v)?);
        let logits = (q.matmul(&k.t()?)? / (size as f64).sqrt())?;
        let logits = match mask {
            Some(bias) => logits.broadcast_add(bias)?,
            None => logits,
        };
        let ctx = ops::softmax(&logits, D::Minus1)?
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n, d))?;
        let x = (x + self.out.forward(&ctx)?)?;
        let f = self.up.forward(&norm(&self.second, &x)?)?.gelu_erf()?;
        x + self.down.forward(&f)?
    }
}

pub(crate) struct Transformer {
    blocks: Vec<Block>,
    last: LayerNorm,
}

impl Transformer {
    pub(crate) fn new(cfg: TransformerConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Self::with_eps(cfg, 1e-6, vb)
    }

    pub(crate) fn with_eps(cfg: TransformerConfig, eps: f64, vb: VarBuilder<'_>) -> Result<Self> {
        cfg.validate()?;
        let blocks = (0..cfg.depth)
            .map(|i| Block::new(cfg, eps, vb.pp("encoder.layer").pp(i)))
            .collect::<Result<_>>()?;
        Ok(Self {
            blocks,
            last: layer_norm(cfg.width, eps, vb.pp("layernorm"))?,
        })
    }
    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_masked(input, None)
    }

    pub(crate) fn forward_masked(&self, input: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut x = input.clone();
        for block in &self.blocks {
            x = block.forward(&x, mask)?;
        }
        norm(&self.last, &x)
    }
}

pub(crate) fn learned(
    shape: impl Into<candle_core::Shape>,
    name: &str,
    vb: &VarBuilder<'_>,
) -> Result<Tensor> {
    vb.get_with_hints(
        shape,
        name,
        candle_nn::Init::Randn {
            mean: 0.,
            stdev: 0.02,
        },
    )
}
