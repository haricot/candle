//! Versioned metadata and admission shared by Cargo embedding and runtime.
//! The producer supplies the target, image hashes and launch recipes. Only
//! the supported Candle kernel ABI, not a GPU architecture, lives here.
use candle_kernel_catalog::{
    native_admission::{verify_symbol_map, Inventory, NativeSymbols},
    VerifiedArtifact, NATIVE_ABI,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

#[path = "catalogue_recipes.rs"]
mod catalogue_recipes;
pub(super) use catalogue_recipes::CatalogueRecipes;

pub(super) const INDEX: &str = "native-catalog.json";
const SCHEMA: &str = "CANDLE-CUDA-KERNEL-CATALOG-V2";
const MAX_INDEX: usize = 1024 * 1024;
const MAX_CUBIN: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ImagePolicy {
    Ptx,
    CubinOnly,
    CubinPreferred,
}

pub(super) struct Cubin {
    pub sha256: String,
    pub bytes: Vec<u8>,
}

pub(super) struct Image {
    pub ptx: VerifiedArtifact,
    pub symbols: NativeSymbols,
    pub cubin: Option<Cubin>,
}

pub(super) struct Catalogue {
    pub inventory: Inventory,
    pub policy: ImagePolicy,
    pub images: HashMap<String, Image>,
    pub recipes: CatalogueRecipes,
}

#[derive(Clone, Copy)]
pub(super) enum Format {
    Ptx,
    Cubin,
}

impl Format {
    pub(super) fn suffix(self) -> &'static str {
        match self {
            Self::Ptx => "ptx",
            Self::Cubin => "cubin",
        }
    }

    fn max_bytes(self) -> usize {
        match self {
            Self::Ptx => candle_kernel_catalog::MAX_PTX_BYTES,
            Self::Cubin => MAX_CUBIN,
        }
    }
}

pub(super) struct Directory(PathBuf);

impl Directory {
    pub(super) fn open(root: &Path) -> Result<Self, String> {
        if !root.is_absolute() || !root.is_dir() {
            return Err("CUDA catalogue directory must be an existing absolute directory".into());
        }
        Ok(Self(root.canonicalize().map_err(|e| e.to_string())?))
    }

    #[allow(dead_code)] // Only called by the Cargo embedder.
    pub(super) fn root(&self) -> &Path {
        &self.0
    }

    pub(super) fn image_path(family: &str, format: Format) -> PathBuf {
        Path::new(family).join(format!("{family}.{}", format.suffix()))
    }

    fn read(&self, relative: &Path, limit: usize) -> Result<Vec<u8>, String> {
        let path = self.0.join(relative);
        let canonical = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !canonical.starts_with(&self.0) || !canonical.is_file() {
            return Err(format!("invalid CUDA catalogue file: {}", path.display()));
        }
        let mut bytes = Vec::new();
        fs::File::open(canonical)
            .map_err(|e| e.to_string())?
            .take((limit + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > limit {
            return Err(format!(
                "CUDA catalogue file exceeds budget: {}",
                path.display()
            ));
        }
        Ok(bytes)
    }

    pub(super) fn index(&self) -> Result<Vec<u8>, String> {
        self.read(Path::new(INDEX), MAX_INDEX)
    }

    pub(super) fn image(&self, family: &str, format: Format) -> Result<Vec<u8>, String> {
        self.read(&Self::image_path(family, format), format.max_bytes())
    }
}

fn object<'a>(value: &'a Value, field: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{field} is not an object"))
}

fn digest<'a>(value: &'a Value, label: &str) -> Result<&'a str, String> {
    value
        .as_str()
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
        .ok_or_else(|| format!("{label} must be a lowercase SHA-256 digest"))
}

impl Catalogue {
    pub(super) fn read(
        index: &[u8],
        mut read: impl FnMut(&str, Format) -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        if index.len() > MAX_INDEX {
            return Err("CUDA catalogue index exceeds budget".into());
        }
        let v: Value = serde_json::from_slice(index).map_err(|e| e.to_string())?;
        if v["schema"].as_str() != Some(SCHEMA) || v["abi"].as_str() != Some(NATIVE_ABI) {
            return Err(
                "unsupported CUDA catalogue schema/ABI; convert legacy bundles before use".into(),
            );
        }
        let target_cc = v["target_cc"]
            .as_u64()
            .and_then(|cc| cc.try_into().ok())
            .ok_or("invalid CUDA catalogue target")?;
        let policy = match v["image_policy"].as_str() {
            Some("ptx") => ImagePolicy::Ptx,
            Some("cubin-only") => ImagePolicy::CubinOnly,
            Some("cubin-preferred") => ImagePolicy::CubinPreferred,
            _ => return Err("invalid catalogue image policy".into()),
        };
        let families = object(&v["families"], "catalogue family inventory")?;
        let inventory = Inventory::new(target_cc, families.keys().cloned().collect())?;
        let mut images = HashMap::with_capacity(families.len());
        for (family, metadata) in families {
            let hash = digest(&metadata["sha256"], family)?;
            let symbols: NativeSymbols = match &metadata["symbols"] {
                Value::Null => None,
                other => Some(
                    serde_json::from_value::<BTreeMap<String, String>>(other.clone())
                        .map_err(|e| format!("invalid {family} symbol map: {e}"))?,
                ),
            };
            let ptx = inventory.verify_image(
                family,
                family,
                target_cc,
                hash,
                String::from_utf8(read(family, Format::Ptx)?).map_err(|e| e.to_string())?,
            )?;
            verify_symbol_map(&ptx, &symbols)?;
            verify_launch_map(family, &ptx, &symbols)?;
            let cubin = match (policy, metadata.get("cubin")) {
                (ImagePolicy::Ptx, None) => None,
                (ImagePolicy::Ptx, Some(_)) => {
                    return Err("PTX-only catalogue declares a CUBIN".into())
                }
                (_, None) => return Err(format!("missing catalogue CUBIN: {family}")),
                (_, Some(record)) => {
                    let sha = digest(&record["sha256"], family)?;
                    let bytes = read(family, Format::Cubin)?;
                    if bytes.len() < 64 || bytes.len() > MAX_CUBIN || !bytes.starts_with(b"\x7fELF")
                    {
                        return Err(format!("invalid catalogue CUBIN: {family}"));
                    }
                    if record["bytes"].as_u64() != Some(bytes.len() as u64)
                        || format!("{:x}", Sha256::digest(&bytes)) != sha
                    {
                        return Err(format!("CUBIN {family} digest/size mismatch"));
                    }
                    Some(Cubin {
                        sha256: sha.to_owned(),
                        bytes,
                    })
                }
            };
            images.insert(
                family.clone(),
                Image {
                    ptx,
                    symbols,
                    cubin,
                },
            );
        }
        inventory.check_rows(
            images
                .iter()
                .map(|(name, image)| (name.as_str(), &image.ptx)),
        )?;
        let recipes = CatalogueRecipes::parse(
            &v["recipes"],
            &v["mmq"],
            target_cc,
            |family| images.get(family).map(|row| &row.ptx),
            |family, key| {
                images
                    .get(family)
                    .and_then(|row| row.symbols.as_ref())
                    .is_some_and(|s| s.contains_key(key))
            },
        )?;
        Ok(Self {
            inventory,
            policy,
            images,
            recipes,
        })
    }
}

// These are parameter widths of the Rust call sites, not per-device recipes.
fn verify_launch_map(
    family: &str,
    artifact: &VerifiedArtifact,
    map: &NativeSymbols,
) -> Result<(), String> {
    let contract: &[(&str, &[u32])] = match family {
        "mmq_quantize" => &[
            ("D4", &[64, 64, 64, 64, 64, 64, 64, 64, 32, 32]),
            ("DS4", &[64, 64, 64, 64, 64, 64, 64, 64, 32, 32]),
            ("D2S6", &[64, 64, 64, 64, 64, 64, 64, 64, 32, 32]),
        ],
        "moe_simt_f16" => &[
            ("count", &[64, 64, 32]),
            ("scan", &[64, 64, 32]),
            ("gemm", &[64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32]),
        ],
        "moe_gguf" => {
            // Preserve the ABI marker of existing qualified images.
            if !artifact.has_entry("candle_dkr_moe_gguf_warp_tail_v1") {
                return Err("unsupported GGUF MoE image ABI".into());
            }
            const GEMM: &[u32] = &[64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32, 32];
            &[
                ("quantize", &[64, 64, 32, 32]),
                ("q8_0", GEMM),
                ("q4_k", GEMM),
                ("q2_k", GEMM),
                ("q3_k", GEMM),
                ("q5_k", GEMM),
                ("q6_k", GEMM),
            ]
        }
        _ if family.starts_with("mmq_instance_") => {
            if let Some(map) = map {
                let declarations = catalogue_recipes::parameter_widths(artifact.ptx());
                for (key, name) in map {
                    check_params(
                        family,
                        key,
                        name,
                        &declarations,
                        &[
                            64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
                            32, 32, 32, 32, 32,
                        ],
                    )?;
                }
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    let declarations = catalogue_recipes::parameter_widths(artifact.ptx());
    for (key, widths) in contract {
        let name = map
            .as_ref()
            .and_then(|m| m.get(*key))
            .ok_or_else(|| format!("missing launch ABI key {family}/{key}"))?;
        check_params(family, key, name, &declarations, widths)?;
    }
    Ok(())
}

fn check_params(
    family: &str,
    key: &str,
    name: &str,
    widths: &HashMap<String, Option<Vec<u32>>>,
    expected: &[u32],
) -> Result<(), String> {
    if widths.get(name).and_then(|w| w.as_deref()) == Some(expected) {
        Ok(())
    } else {
        Err(format!("launch ABI parameter mismatch for {family}/{key}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_manifest_is_not_a_fallback() {
        for index in [
            &b"{"[..],
            &b"{}"[..],
            &br#"{"schema":"CANDLE-DKR-NATIVE-CATALOG-V1","target_cc":61}"#[..],
            &br#"{"schema":"CANDLE-CUDA-KERNEL-CATALOG-V2","abi":"unknown"}"#[..],
        ] {
            assert!(Catalogue::read(index, |_, _| panic!(
                "unrecognised contract must not read images"
            ))
            .is_err());
        }
    }

    #[test]
    fn validates_image_hashes_and_exact_target_before_launch_metadata() {
        let ptx =
            ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry sample() { ret; }\n";
        let sha = format!("{:x}", Sha256::digest(ptx.as_bytes()));
        let mut index = json!({
            "schema": SCHEMA, "abi": NATIVE_ABI, "target_cc": 80,
            "image_policy": "ptx", "families": {"any_family": {"sha256": sha}},
        });
        let read = |content: &Value, bytes: &str| {
            Catalogue::read(content.to_string().as_bytes(), |_, _| {
                Ok(bytes.as_bytes().to_vec())
            })
            .err()
            .unwrap()
        };
        assert!(read(&index, &format!("{ptx}// changed")).contains("digest mismatch"));
        index["target_cc"] = json!(61);
        assert!(read(&index, ptx).contains("target"));
        index["target_cc"] = json!(80);
        index["image_policy"] = json!("cubin-only");
        assert!(read(&index, ptx).contains("missing catalogue CUBIN"));
        index["families"]["any_family"]["cubin"] = json!({"sha256":"0".repeat(64),"bytes":64});
        assert!(read(&index, ptx).contains("invalid catalogue CUBIN"));
    }

    #[test]
    fn launch_maps_cannot_change_host_argument_widths() {
        let ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry mark(.param .u64 x, .param .u32 i) { ret; }\n";
        let sha = format!("{:x}", Sha256::digest(ptx.as_bytes()));
        let a = VerifiedArtifact::new(ptx.into(), 80, &sha).unwrap();
        let declarations = catalogue_recipes::parameter_widths(a.ptx());
        assert!(check_params("family", "operation", "mark", &declarations, &[64, 32]).is_ok());
        assert!(check_params("family", "operation", "mark", &declarations, &[32, 64]).is_err());
        assert!(check_params("family", "operation", "absent", &declarations, &[64, 32]).is_err());
    }
}
