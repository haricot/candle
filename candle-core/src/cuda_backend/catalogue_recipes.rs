//! Validate producer-owned CUDA launch plans and the host-call ABI in the PTX.
//! Used for both disk admission and sealed-build verification.
use candle_kernel_catalog::{
    bf16_recipe::{Bf16MatmulRoute, Bf16Recipe},
    fp4_recipe::Fp4Recipe,
    fp8_recipe::Fp8Recipe,
    routed_recipe::{RoutedRecipe, GGUF_MOE_ABI, GGUF_MOE_CODECS, MMVQ_CODECS},
};
use candle_kernel_catalog::{
    mmq_recipe::{MmqCodec, MmqRecipe, MmqTile},
    VerifiedArtifact,
};
use serde_json::{Map, Value};
use std::collections::HashMap;

pub(crate) type OwnedMmq = MmqRecipe<Vec<MmqCodec<String, Vec<MmqTile>>>>;

#[derive(Debug)]
pub(crate) struct CatalogueRecipes {
    fp8: Fp8Recipe<String>,
    fp4: Fp4Recipe<String>,
    bf16: Bf16Recipe<String>,
    routed: RoutedRecipe,
    mmq: OwnedMmq,
}

type Result<T> = std::result::Result<T, String>;

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or_else(|| "expected recipe object".into())
}

fn keys(v: &Value, required: &[&str], label: &str) -> Result<()> {
    let v = object(v)?;
    if v.keys().len() != required.len() || required.iter().any(|key| !v.contains_key(*key)) {
        return Err(format!("{label}: missing or unknown recipe fields"));
    }
    Ok(())
}

fn text<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v[field]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 256 && s.bytes().all(|b| (33..=126).contains(&b)))
        .ok_or_else(|| format!("{field}: invalid or missing string"))
}

fn number<N: TryFrom<u64>>(v: &Value, field: &str, max: u64) -> Result<N> {
    v[field]
        .as_u64()
        .filter(|&n| n > 0 && n <= max)
        .and_then(|n| N::try_from(n).ok())
        .ok_or_else(|| format!("{field}: unsigned integer outside recipe bounds"))
}

fn block(v: &Value, field: &str) -> Result<(u32, u32, u32)> {
    let values = v[field]
        .as_array()
        .filter(|v| v.len() == 3)
        .ok_or_else(|| format!("{field}: expected three CUDA block dimensions"))?;
    let dims = values
        .iter()
        .map(|x| {
            x.as_u64()
                .filter(|n| (1..=1024).contains(n))
                .map(|n| n as u32)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("{field}: CUDA block dimension out of bounds"))?;
    if dims.iter().product::<u32>() > 1024 || dims[2] > 64 {
        return Err(format!("{field}: invalid CUDA block size"));
    }
    Ok((dims[0], dims[1], dims[2]))
}

// Read only parameter declarations; do not infer ABI from mangled names.
// Keep one index per used family so verifying a large PTX module does not
// rescan its body once for each batch, dtype or tile.
pub(crate) fn parameter_widths(ptx: &str) -> HashMap<String, Option<Vec<u32>>> {
    // Use the same comment view as VerifiedArtifact. A commented-out entry
    // must not stand in for or overwrite the executable declaration.
    let mut clean = String::with_capacity(ptx.len());
    let mut chars = ptx.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '/' && chars.peek() == Some(&'/') {
            for next in chars.by_ref() {
                if next == '\n' {
                    clean.push('\n');
                    break;
                }
            }
        } else if ch == '/' && chars.peek() == Some(&'*') {
            chars.next();
            clean.push(' ');
            let mut star = false;
            for next in chars.by_ref() {
                if star && next == '/' {
                    break;
                }
                if next == '\n' {
                    clean.push('\n');
                }
                star = next == '*';
            }
        } else {
            clean.push(ch);
        }
    }
    let mut offset = 0;
    let mut entries = HashMap::new();
    for line in clean.split_inclusive('\n') {
        offset += line.len();
        let line = line.trim_start();
        let Some((before, after)) = line.split_once(".entry") else {
            continue;
        };
        if !matches!(before.trim(), "" | ".visible" | ".weak" | ".extern")
            || !after.starts_with(char::is_whitespace)
        {
            continue;
        }
        let declaration = &clean[offset - line.len() + before.len() + ".entry".len()..];
        let Some((name, suffix)) = declaration.split_once('(') else {
            continue;
        };
        let Some((params, _)) = suffix.split_once(')') else {
            continue;
        };
        let actual: Option<Vec<_>> = if params.trim().is_empty() {
            Some(Vec::new())
        } else {
            params
                .split(',')
                .map(|p| {
                    let mut words = p.split_whitespace();
                    if words.next()? != ".param" {
                        return None;
                    }
                    match words.next()? {
                        ".u64" | ".b64" | ".s64" | ".f64" => Some(64),
                        ".u32" | ".b32" | ".s32" | ".f32" => Some(32),
                        _ => None,
                    }
                })
                .collect()
        };
        // Conservatively reject ambiguous names even if called directly on
        // text where VerifiedArtifact did not yet check the entry inventory.
        entries
            .entry(name.trim().to_owned())
            .and_modify(|previous| *previous = None)
            .or_insert(actual);
    }
    entries
}

struct Verifier<A> {
    artifact: A,
    entries: HashMap<String, HashMap<String, Option<Vec<u32>>>>,
}

impl<'a, A: Fn(&str) -> Option<&'a VerifiedArtifact>> Verifier<A> {
    fn check(&mut self, family: &str, name: &str, expected: &[u32]) -> Result<()> {
        if !self.entries.contains_key(family) {
            let ptx = (self.artifact)(family)
                .ok_or_else(|| format!("missing recipe artifact family {family}"))?;
            self.entries
                .insert(family.into(), parameter_widths(ptx.ptx()));
        }
        let widths = self.entries[family]
            .get(name)
            .ok_or_else(|| format!("missing PTX entry {family}/{name}"))?;
        if widths.as_deref() != Some(expected) {
            return Err(format!(
                "PTX argument widths do not match CUDA launch ABI: {family}/{name}"
            ));
        }
        Ok(())
    }

    fn named(&mut self, family: &str, v: &Value, key: &str, expected: &[u32]) -> Result<String> {
        let value = text(v, key)?;
        self.check(family, value, expected)?;
        Ok(value.into())
    }
}

fn require_mapping(symbol: &impl Fn(&str, &str) -> bool, family: &str, key: &str) -> Result<()> {
    if !symbol(family, key) {
        return Err(format!("missing symbol mapping {family}/{key}"));
    }
    Ok(())
}

impl CatalogueRecipes {
    pub(crate) fn parse<'a>(
        recipes: &Value,
        mmq: &Value,
        target_cc: u32,
        artifact: impl Fn(&str) -> Option<&'a VerifiedArtifact>,
        symbol: impl Fn(&str, &str) -> bool,
    ) -> Result<Self> {
        let mut verifier = Verifier {
            artifact,
            entries: HashMap::new(),
        };
        keys(
            recipes,
            &["fp8", "fp4", "bf16", "routed"],
            "recipe inventory",
        )?;
        let fp8 = &recipes["fp8"];
        keys(
            fp8,
            &[
                "simt_gemv",
                "simt_prefill",
                "dp4a_gemv",
                "dp4a_prefill",
                "quantize",
                "prefill_tokens",
                "rows_per_block",
                "threads",
                "k_alignment",
                "groups",
            ],
            "FP8",
        )?;
        let groups: [usize; 3] = fp8["groups"]
            .as_array()
            .filter(|a| a.len() == 3)
            .and_then(|a| {
                a.iter()
                    .map(|x| {
                        x.as_u64()
                            .filter(|n| (1..=4096).contains(n))
                            .map(|n| n as usize)
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .and_then(|a| a.try_into().ok())
            .ok_or("FP8 activation groups must contain exactly three bounded integers")?;
        let k_alignment: usize = number(fp8, "k_alignment", 4096)?;
        // F8E-v1 checkpoint packing fixes the physical alignment separately
        // from the producer-selected activation groups and launch geometry.
        if k_alignment != 128
            || !(groups[0] < groups[1] && groups[1] < groups[2])
            || groups.iter().any(|g| k_alignment % *g != 0)
        {
            return Err("FP8 activation groups incompatible with F8E-v1 layout".into());
        }
        const FP8_SIMT: &[u32] = &[64, 64, 64, 64, 32, 32, 32, 32, 32];
        const FP8_DP4A: &[u32] = &[64, 64, 64, 64, 64, 32, 32, 32, 32];
        let fp8 = Fp8Recipe {
            simt_gemv: verifier.named("quantized", fp8, "simt_gemv", FP8_SIMT)?,
            simt_prefill: verifier.named("quantized", fp8, "simt_prefill", FP8_SIMT)?,
            dp4a_gemv: verifier.named("quantized", fp8, "dp4a_gemv", FP8_DP4A)?,
            dp4a_prefill: verifier.named("quantized", fp8, "dp4a_prefill", FP8_DP4A)?,
            quantize: verifier.named("quantized", fp8, "quantize", &[64, 64, 64, 32, 32, 32])?,
            prefill_tokens: number(fp8, "prefill_tokens", 1024)?,
            rows_per_block: number(fp8, "rows_per_block", 1024)?,
            threads: number(fp8, "threads", 1024)?,
            k_alignment,
            groups,
        };

        let p = &recipes["fp4"];
        keys(
            p,
            &[
                "scalar",
                "cast",
                "quantize",
                "reference",
                "tiled",
                "mx_vec",
                "mx_mat",
                "mx_moe",
                "auto_cc",
                "min_dp4a_cc",
                "auto_min_n",
                "auto_min_k",
                "auto_min_batch",
                "scalar_threads",
                "cast_threads",
                "quant_threads",
                "warp",
                "matrix_warps",
                "tile_n",
                "tile_m",
            ],
            "FP4",
        )?;
        let auto_cc: u32 = number(p, "auto_cc", 65535)?;
        let min_dp4a_cc: u32 = number(p, "min_dp4a_cc", 65535)?;
        let warp: u32 = number(p, "warp", 64)?;
        let matrix_warps: u32 = number(p, "matrix_warps", 1024)?;
        if auto_cc != target_cc || min_dp4a_cc > target_cc || warp * matrix_warps > 1024 {
            return Err("FP4 launch block or target exceeds CUDA capability".into());
        }
        let vectors = p["mx_vec"]
            .as_array()
            .filter(|v| v.len() == 8)
            .ok_or("FP4 requires eight vector entries")?;
        let vectors = vectors
            .iter()
            .map(|entry| {
                let name = entry.as_str().ok_or("invalid FP4 vector entry")?;
                verifier.check("quantized", name, &[64, 64, 64, 32, 32, 32, 32])?;
                Ok::<_, String>(name.to_owned())
            })
            .collect::<Result<Vec<_>>>()?;
        let mx_vec = vectors.try_into().map_err(|_| "invalid FP4 vector count")?;
        const FP4_MAT: &[u32] = &[64, 64, 32, 64, 64, 32, 32, 32, 32, 32];
        let fp4 = Fp4Recipe {
            scalar: verifier.named("quantized", p, "scalar", &[64, 64, 32, 64, 64, 32, 32, 32])?,
            cast: verifier.named("quantized", p, "cast", &[64, 64, 32])?,
            quantize: verifier.named("quantized", p, "quantize", &[64, 64, 32, 32])?,
            reference: verifier.named("quantized", p, "reference", FP4_MAT)?,
            tiled: verifier.named("quantized", p, "tiled", FP4_MAT)?,
            mx_vec,
            mx_mat: verifier.named("quantized", p, "mx_mat", &[64, 64, 64, 32, 32, 32, 32, 32])?,
            mx_moe: verifier.named(
                "quantized",
                p,
                "mx_moe",
                &[64, 64, 64, 64, 32, 32, 32, 32, 32, 32],
            )?,
            auto_cc,
            min_dp4a_cc,
            auto_min_n: number(p, "auto_min_n", 65535)?,
            auto_min_k: number(p, "auto_min_k", 65535)?,
            auto_min_batch: number(p, "auto_min_batch", 65535)?,
            scalar_threads: number(p, "scalar_threads", 1024)?,
            cast_threads: number(p, "cast_threads", 1024)?,
            quant_threads: number(p, "quant_threads", 1024)?,
            warp,
            matrix_warps,
            tile_n: number(p, "tile_n", 65535)?,
            tile_m: number(p, "tile_m", 65535)?,
        };

        let b = &recipes["bf16"];
        keys(b, &["matmul", "cast_to_f32", "cast_from_f32"], "BF16")?;
        let bf16 = Bf16Recipe {
            matmul: match text(b, "matmul")? {
                "cublas-sgemm-f32-round-bf16" => Bf16MatmulRoute::WidenF32,
                "cublas-native-bf16" if target_cc >= 80 => Bf16MatmulRoute::Native,
                _ => return Err("BF16 GEMM route incompatible with target".into()),
            },
            cast_to_f32: verifier.named("cast", b, "cast_to_f32", &[64; 5])?,
            cast_from_f32: verifier.named("cast", b, "cast_from_f32", &[64; 5])?,
        };

        let r = &recipes["routed"];
        keys(
            r,
            &[
                "max_batch",
                "quant_threads",
                "warp",
                "small_warps",
                "large_warps",
                "small_batch",
                "row_padding",
                "q8_block",
                "q8_bytes",
                "max_experts",
                "simt_threads",
                "simt_tile_n",
                "simt_shared",
                "gguf_tile_n",
                "gguf_shared_base",
                "gguf_shared_limit",
                "mmvq_family",
                "simt_family",
                "gguf_family",
                "simt_input",
                "gguf_input",
                "gguf_abi",
            ],
            "routed",
        )?;
        for (field, expected) in [
            ("mmvq_family", "mmvq_gguf"),
            ("simt_family", "moe_simt_f16"),
            ("gguf_family", "moe_gguf"),
            ("simt_input", "f16"),
            ("gguf_input", "f32"),
            ("gguf_abi", GGUF_MOE_ABI),
        ] {
            if text(r, field)? != expected {
                return Err(format!("routed {field} differs from host launch ABI"));
            }
        }
        let routed = RoutedRecipe {
            max_batch: number(r, "max_batch", 8)?,
            quant_threads: number(r, "quant_threads", 1024)?,
            warp: number(r, "warp", 64)?,
            small_warps: number(r, "small_warps", 1024)?,
            large_warps: number(r, "large_warps", 1024)?,
            small_batch: number(r, "small_batch", 8)?,
            row_padding: number(r, "row_padding", 65536)?,
            q8_block: number(r, "q8_block", 65535)?,
            q8_bytes: number(r, "q8_bytes", 65535)?,
            max_experts: number(r, "max_experts", 1024)?,
            simt_threads: number(r, "simt_threads", 1024)?,
            simt_tile_n: number(r, "simt_tile_n", 65535)?,
            simt_shared: number(r, "simt_shared", 65535)?,
            gguf_tile_n: number(r, "gguf_tile_n", 65535)?,
            gguf_shared_base: number(r, "gguf_shared_base", 65535)?,
            gguf_shared_limit: number(r, "gguf_shared_limit", 65536)?,
        };
        if routed.q8_block != 32
            || routed.q8_bytes != 36
            || routed.row_padding % routed.q8_block != 0
            || routed.small_batch > routed.max_batch
            || [routed.small_warps, routed.large_warps]
                .iter()
                .any(|&w| routed.warp * w > 1024)
            || routed.gguf_shared_base > routed.gguf_shared_limit
        {
            return Err("routed launch boundaries incompatible with host ABI".into());
        }
        for dtype in ["bf16", "f16", "f32"] {
            verifier.check(
                "mmvq_gguf",
                &format!("mmvq_gguf_quantize_q8_1_{dtype}"),
                &[64, 64, 32, 32],
            )?;
            for codec in MMVQ_CODECS {
                for batch in 1..=routed.max_batch {
                    verifier.check(
                        "mmvq_gguf",
                        &format!("mmvq_gguf_{codec}_{dtype}_plain_cuda{batch}"),
                        &[64, 64, 64, 32, 32, 32, 32],
                    )?;
                }
            }
        }
        for key in ["count", "scan", "gemm"] {
            require_mapping(&symbol, "moe_simt_f16", key)?;
        }
        require_mapping(&symbol, "moe_gguf", "quantize")?;
        for codec in GGUF_MOE_CODECS {
            require_mapping(&symbol, "moe_gguf", codec)?;
        }

        keys(
            mmq,
            &[
                "row_tile",
                "quant_padding",
                "warp",
                "max_shared_bytes",
                "grid_x_limit",
                "batch_limit",
                "quant_block",
                "matrix_block",
                "codecs",
            ],
            "MMQ",
        )?;
        let max_shared_bytes = number(mmq, "max_shared_bytes", 65536)?;
        let codecs = &mmq["codecs"];
        keys(codecs, MMVQ_CODECS, "MMQ codec table")?;
        for key in ["D4", "DS4", "D2S6"] {
            require_mapping(&symbol, "mmq_quantize", key)?;
        }
        let codecs = MMVQ_CODECS
            .iter()
            .map(|&name| {
                let row = &codecs[name];
                keys(row, &["tiles"], "MMQ codec")?;
                let candidates = row["tiles"]
                    .as_array()
                    .filter(|a| !a.is_empty() && a.len() <= 128)
                    .ok_or("missing or oversized MMQ tile table")?;
                let family = format!("mmq_instance_{name}");
                let mut last = 0;
                let mut tiles = Vec::with_capacity(candidates.len());
                for tile in candidates {
                    keys(tile, &["width", "shared_bytes"], "MMQ tile")?;
                    let width = number(tile, "width", 1024)?;
                    let shared_bytes = number(tile, "shared_bytes", u64::from(max_shared_bytes))?;
                    if width <= last {
                        return Err("MMQ tile widths must be strictly increasing".into());
                    }
                    last = width;
                    for checked in [0, 1] {
                        require_mapping(&symbol, &family, &format!("{width}:{checked}"))?;
                    }
                    tiles.push(MmqTile {
                        width,
                        shared_bytes,
                    });
                }
                Ok(MmqCodec {
                    name: name.into(),
                    tiles,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mmq = MmqRecipe {
            row_tile: number(mmq, "row_tile", 1024)?,
            quant_padding: number(mmq, "quant_padding", 65536)?,
            warp: number(mmq, "warp", 64)?,
            max_shared_bytes,
            grid_x_limit: number(mmq, "grid_x_limit", i32::MAX as u64)?,
            batch_limit: number(mmq, "batch_limit", i32::MAX as u64)?,
            quant_block: block(mmq, "quant_block")?,
            matrix_block: block(mmq, "matrix_block")?,
            codecs,
        };
        if mmq.matrix_block.0 != mmq.warp || mmq.quant_padding % 32 != 0 {
            return Err("MMQ block or quantization padding incompatible with launch ABI".into());
        }
        Ok(Self {
            fp8,
            fp4,
            bf16,
            routed,
            mmq,
        })
    }

    pub(crate) fn fp8(&self) -> Fp8Recipe<&str> {
        self.fp8.borrowed()
    }
    pub(crate) fn fp4(&self) -> Fp4Recipe<&str> {
        self.fp4.borrowed()
    }
    pub(crate) fn bf16(&self) -> Bf16Recipe<&str> {
        self.bf16.borrowed()
    }
    pub(crate) fn routed(&self) -> RoutedRecipe {
        self.routed
    }
    pub(crate) fn mmq(&self) -> &OwnedMmq {
        &self.mmq
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    #[test]
    fn compares_ptx_parameter_widths_without_requiring_mangled_names() {
        let ptx = r#".version 8.0
.target sm_80
.address_size 64
// .entry fake(.param .u32 id)
    .visible .entry custom(
      .param .u64 pointer,
      .param .f32 /* scale comment */ scale,
      .param .b32 size
    ) { ret; }
/*
.visible .entry custom(.param .u32 pointer, .param .f32 scale, .param .b32 size) { ret; }
*/
"#;
        let digest = format!("{:x}", Sha256::digest(ptx));
        let ptx = VerifiedArtifact::new(ptx.into(), 80, &digest).unwrap();
        let mut verifier = Verifier {
            artifact: |_: &str| Some(&ptx),
            entries: HashMap::new(),
        };
        assert!(verifier
            .check("custom_family", "custom", &[64, 32, 32])
            .is_ok());
        assert!(verifier
            .check("custom_family", "custom", &[32, 32, 32])
            .is_err());
        assert!(verifier.check("custom_family", "fake", &[32]).is_err());
    }

    #[test]
    fn rejects_out_of_range_cuda_blocks() {
        assert_eq!(block(&json!({"block": [32,8,1]}), "block"), Ok((32, 8, 1)));
        for dimensions in [[0, 8, 1], [32, 33, 1], [1, 1, 65], [1024, 1024, 1024]] {
            assert!(block(&json!({"block": dimensions}), "block").is_err());
        }
    }
}
