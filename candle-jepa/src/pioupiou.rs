//! Pioupiou JEPA 1.8, text component only. No weights or engine included.
//! The binary layout, feature conventions and evaluation target correspond to
//! https://github.com/ricuicui/pioupiou-jepa/tree/v1.8.0 (Tony dev web).
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const DIM: usize = 64;
const HIDDEN: usize = 128;
const ONLINE: usize = 65_536;
const TARGET: usize = 8_192;
const WEIGHT_BYTES: usize = 19_006_746;
const DIGEST: &str = "1e853c43858c09414e0718917169ae4569ee757bdfe1671568ed24c2eb6a7fab";

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// Pinned ranges for the two published 1.8.0 layouts. Verify the GGUF index
// before seeking, then authenticate only the selected entry against its own
// pinned digest. Never unpack paths read from an archive.
fn core_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let (index_len, index_hash, offset) = match f.metadata()?.len() {
        1_925_269_184 => (
            11_712,
            "1e66b8421e3a820f6f8d622013419922482a66358fd1c2adf0a9e19480b2325f",
            1_876_217_376,
        ),
        1_110_507_104 => (
            8_416,
            "5dacd5a56d2c24beb6d8ed6213cfd02fcfe61da04473c0273930651de491f877",
            1_061_455_296,
        ),
        19_006_746 => (0, "", 0),
        814_763_264 => anyhow::bail!("use shard 00002, which contains poids/jepa.bin"),
        size => anyhow::bail!(
            "unrecognized size {size}, expected v1.8.0 jepa.bin, single GGUF or shard 00002"
        ),
    };
    if index_len > 0 {
        let mut index = vec![0; index_len];
        f.read_exact(&mut index)?;
        ensure!(digest(&index) == index_hash, "unknown GGUF index");
        f.seek(SeekFrom::Start(offset))?;
    }
    let mut data = vec![0; WEIGHT_BYTES];
    f.read_exact(&mut data)?;
    ensure!(digest(&data) == DIGEST, "wrong SHA-256 for poids/jepa.bin");
    Ok(data)
}

// Pioupiou v1.8 maps one ASCII numeral to one zero, retaining the number
// of digits. Accent folding here is specific to the released checkpoint.
fn normalize(c: char) -> char {
    const FROM: &str = "àâäéèêëîïôöùûüçÿ";
    const TO: &[u8] = b"aaaeeeeiioouuucy";
    if c.is_ascii_digit() {
        return '0';
    }
    FROM.chars()
        .position(|v| v == c)
        .map_or(c, |i| TO[i] as char)
}

fn bucket(s: &str, rows: usize) -> u32 {
    let hash = s.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    (hash % rows as u64) as u32
}

fn feature_ids(text: &str, rows: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut word = String::new();
    for c in text.to_lowercase().chars().map(normalize).chain([' ']) {
        if c.is_alphanumeric() {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            out.push(bucket(&format!("m:{word}"), rows));
            let marked = format!("<{word}>");
            let mut letters = marked.char_indices();
            // Slice the original UTF-8 bytes at code point boundaries.
            let mut end = marked.char_indices().skip(3);
            for _ in word.chars() {
                let start = letters.next().unwrap().0;
                let stop = end.next().map_or(marked.len(), |pair| pair.0);
                out.push(bucket(&marked[start..stop], rows));
            }
            word.clear();
        }
        if "+-×*/÷=%€$£?".contains(c) {
            out.push(bucket(&format!("s:{c}"), rows));
        }
    }
    out
}

struct Layer {
    weights: Tensor,
    bias: Tensor,
}

impl Layer {
    fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.matmul(&self.weights.t()?)?.broadcast_add(&self.bias)
    }
}

struct TextEncoder {
    table: Tensor,
    projection: Layer,
}

impl TextEncoder {
    fn run(&self, text: &str) -> Result<Tensor> {
        let dev = self.table.device();
        let ids = feature_ids(text, self.table.dim(0)?);
        let n = ids.len();
        let pooled = if n == 0 {
            Tensor::zeros((1, DIM), DType::F32, dev)?
        } else {
            // Sum instead of mean. The scale is inverse square-root of
            // the number of hashed features, including collisions.
            let indices = Tensor::from_vec(ids, n, dev)?;
            let sum = self.table.index_select(&indices, 0)?.sum_keepdim(0)?;
            sum.affine(f64::from((n as f32).sqrt().recip()), 0.)?
        };
        Ok(self.projection.apply(&pooled)?.tanh()?.squeeze(0)?)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    device: &'a Device,
}

impl Reader<'_> {
    fn take<S: Into<candle_core::Shape>>(&mut self, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        let len = shape.elem_count() * 4;
        let (raw, tail) = self
            .bytes
            .split_at_checked(len)
            .context("incomplete tensor")?;
        self.bytes = tail;
        let values = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(Tensor::from_vec(values, shape, self.device)?)
    }

    fn linear(&mut self, input: usize, output: usize) -> Result<Layer> {
        Ok(Layer {
            weights: self.take((output, input))?,
            bias: self.take(output)?,
        })
    }

    fn encoder(&mut self, rows: usize) -> Result<TextEncoder> {
        Ok(TextEncoder {
            table: self.take((rows, DIM))?,
            projection: self.linear(DIM, DIM)?,
        })
    }
}

/// Frozen online and target encoders, plus the next-sentence predictor.
pub struct Pioupiou {
    online: TextEncoder,
    target: TextEncoder,
    hidden: Layer,
    output: Layer,
}

impl Pioupiou {
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let data = core_bytes(path.as_ref())?;
        ensure!(&data[..6] == b"PJEPA1", "expected PJEPA1");
        let dims = data[6..26]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
        ensure!(
            dims.eq([ONLINE, DIM, DIM, HIDDEN, TARGET]),
            "unexpected model dimensions"
        );
        let mut src = Reader {
            bytes: &data[26..],
            device,
        };
        let model = Self {
            online: src.encoder(ONLINE)?,
            target: src.encoder(TARGET)?,
            hidden: src.linear(2 * DIM, HIDDEN)?,
            output: src.linear(HIDDEN, DIM)?,
        };
        ensure!(src.bytes.is_empty(), "unexpected bytes after predictor");
        Ok(model)
    }

    pub fn encode(&self, text: &str) -> Result<Tensor> {
        self.online.run(text)
    }

    pub fn encode_target(&self, text: &str) -> Result<Tensor> {
        self.target.run(text)
    }

    /// Accepts two [B,64] matrices. The two inputs are both online representations.
    pub fn predict_latents(&self, query: &Tensor, last: &Tensor) -> Result<Tensor> {
        let (b, d) = query.dims2()?;
        ensure!(
            b > 0 && d == DIM && last.dims2()? == (b, d),
            "expected two matching [B,64] inputs"
        );
        let input = Tensor::cat(&[query, last], 1)?;
        Ok(self.output.apply(&self.hidden.apply(&input)?.relu()?)?)
    }

    pub fn predict(&self, query: &str, last: &str) -> Result<Tensor> {
        let q = self.encode(query)?.unsqueeze(0)?;
        let l = self.encode(last)?.unsqueeze(0)?;
        Ok(self.predict_latents(&q, &l)?.squeeze(0)?)
    }

    pub fn scores(&self, query: &str, last: &str, choices: &[&str]) -> Result<Vec<f32>> {
        ensure!(!choices.is_empty(), "no candidates");
        let pred = self.predict(query, last)?;
        let targets = choices
            .iter()
            .map(|s| self.encode_target(s))
            .collect::<Result<Vec<_>>>()?;
        let matrix = Tensor::stack(&targets, 0)?;
        Ok(crate::score_candidates(&pred, &matrix)?.to_vec1()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_trigrams_and_symbols() {
        let expected = [
            "m:ete", "<et", "ete", "te>", "m:雪", "<雪>", "s:€", "m:00", "<00", "00>", "s:?",
        ];
        assert_eq!(
            feature_ids("ÉTÉ 雪€91?", ONLINE),
            expected.map(|s| bucket(s, ONLINE))
        );
        assert!(feature_ids("…", TARGET).is_empty());
    }
    #[test]
    fn bounds_checked() {
        let mut r = Reader {
            bytes: &[0; 7],
            device: &Device::Cpu,
        };
        assert!(r.take(2).is_err());
    }
}
