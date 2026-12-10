//! Reader for trusted Candle CUDA kernel catalogues. This crate requires no CUDA toolkit.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const INDEX: &str = "native-catalog.json";
const SCHEMA: &str = "CANDLE-CUDA-KERNEL-CATALOG-V2";
const ABI: &str = "candle.native.ptx.v1";
const INDEX_LIMIT: usize = 1024 * 1024;
const IMAGE_LIMIT: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum ImagePolicy {
    Ptx,
    CubinOnly,
    CubinPreferred,
}

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Ptx,
    Cubin,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Ptx => "ptx",
            Self::Cubin => "cubin",
        }
    }

    pub fn path(self, family: &str) -> PathBuf {
        Path::new(family).join(format!("{family}.{}", self.extension()))
    }
}

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    abi: String,
    target_cc: u16,
    image_policy: ImagePolicy,
    families: BTreeMap<String, Family>,
}

#[derive(Deserialize)]
struct Family {
    sha256: String,
    cubin: Option<Binary>,
}

#[derive(Deserialize)]
struct Binary {
    sha256: String,
    bytes: usize,
}

pub struct Image<'a> {
    ptx: Cow<'a, [u8]>,
    cubin: Option<Cow<'a, [u8]>>,
}

impl Image<'_> {
    pub fn ptx(&self) -> &str {
        std::str::from_utf8(&self.ptx).expect("verified PTX")
    }

    pub fn cubin(&self) -> Option<&[u8]> {
        self.cubin.as_deref()
    }
}

pub struct Catalog<'a> {
    target_cc: u16,
    policy: ImagePolicy,
    images: BTreeMap<String, Image<'a>>,
}

impl<'a> Catalog<'a> {
    /// Admit all images before returning them. Additional recipe metadata is
    /// available to consumers via the original index, independent of this reader.
    pub fn read(
        index: &[u8],
        mut read: impl FnMut(&str, Format) -> Result<Cow<'a, [u8]>, String>,
    ) -> Result<Self, String> {
        if index.len() > INDEX_LIMIT {
            return Err("CUDA catalogue index exceeds size limit".into());
        }
        let manifest: Manifest = serde_json::from_slice(index).map_err(|e| e.to_string())?;
        if manifest.schema != SCHEMA || manifest.abi != ABI {
            return Err("unsupported CUDA catalogue schema or ABI".into());
        }
        if manifest.target_cc == 0 || manifest.families.is_empty() {
            return Err("CUDA catalogue requires a target and at least one family".into());
        }

        let mut images = BTreeMap::new();
        for (name, family) in manifest.families {
            if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            {
                return Err(format!("invalid CUDA catalogue family {name:?}"));
            }
            if (manifest.image_policy == ImagePolicy::Ptx) == family.cubin.is_some() {
                return Err(format!(
                    "CUBIN record conflicts with image policy for {name}"
                ));
            }
            let ptx = read(&name, Format::Ptx)?;
            verify_digest(&ptx, &family.sha256, &name, Format::Ptx)?;
            let source = std::str::from_utf8(&ptx).map_err(|e| format!("PTX {name}: {e}"))?;
            verify_ptx(source, manifest.target_cc).map_err(|e| format!("PTX {name}: {e}"))?;

            let cubin = family
                .cubin
                .map(|record| {
                    let bytes = read(&name, Format::Cubin)?;
                    if bytes.len() != record.bytes
                        || bytes.len() < 64
                        || !bytes.starts_with(b"\x7fELF")
                    {
                        return Err(format!("invalid CUBIN header or size for {name}"));
                    }
                    verify_digest(&bytes, &record.sha256, &name, Format::Cubin)?;
                    Ok(bytes)
                })
                .transpose()?;
            images.insert(name, Image { ptx, cubin });
        }
        Ok(Self {
            target_cc: manifest.target_cc,
            policy: manifest.image_policy,
            images,
        })
    }

    pub fn target_cc(&self) -> u16 {
        self.target_cc
    }

    pub fn policy(&self) -> ImagePolicy {
        self.policy
    }

    pub fn images(&self) -> &BTreeMap<String, Image<'a>> {
        &self.images
    }
}

fn verify_digest(bytes: &[u8], expected: &str, name: &str, format: Format) -> Result<(), String> {
    if bytes.len() > IMAGE_LIMIT || format!("{:x}", Sha256::digest(bytes)) != expected {
        return Err(format!(
            "CUDA catalogue {} size or SHA-256 mismatch for {name}",
            format.extension()
        ));
    }
    Ok(())
}

// Read PTX directives from the verified bytes. The driver validates the full
// program and resolves the requested entry before Candle can launch it.
fn verify_ptx(source: &str, cc: u16) -> Result<(), &'static str> {
    if source.contains('\0') {
        return Err("interior NUL");
    }
    let mut code = String::new();
    let mut remaining = source;
    while let Some(marker) = remaining
        .as_bytes()
        .windows(2)
        .position(|pair| matches!(pair, b"//" | b"/*"))
    {
        code.push_str(&remaining[..marker]);
        let comment = &remaining[marker..];
        if let Some(block) = comment.strip_prefix("/*") {
            remaining = block.split_once("*/").ok_or("unclosed comment")?.1;
        } else {
            remaining = comment.split_once('\n').map_or("", |(_, after)| after);
        }
        code.push(' ');
    }
    code.push_str(remaining);

    let mut tokens = code
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty());
    let mut target = None;
    let mut address_size = None;
    let mut has_entry = false;
    while let Some(token) = tokens.next() {
        match token {
            ".target" if target.is_none() => target = tokens.next(),
            ".address_size" if address_size.is_none() => address_size = tokens.next(),
            ".target" | ".address_size" => return Err("duplicate target or address size"),
            ".entry" => has_entry = true,
            _ => {}
        }
    }
    let expected = format!("sm_{cc}");
    if target != Some(expected.as_str()) || address_size != Some("64") || !has_entry {
        return Err("target, address size or entry mismatch");
    }
    Ok(())
}

/// Filesystem source rooted in an absolute directory.
pub struct Directory(PathBuf);

impl Directory {
    pub fn open(path: &Path) -> Result<Self, String> {
        if !path.is_absolute() || !path.is_dir() {
            return Err(format!(
                "CUDA catalogue requires an existing absolute directory ({})",
                path.display()
            ));
        }
        path.canonicalize()
            .map(Self)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn root(&self) -> &Path {
        &self.0
    }

    pub fn index(&self) -> Result<Vec<u8>, String> {
        self.read(Path::new(INDEX), INDEX_LIMIT)
    }

    pub fn image(&self, family: &str, format: Format) -> Result<Cow<'static, [u8]>, String> {
        self.read(&format.path(family), IMAGE_LIMIT).map(Cow::Owned)
    }

    fn read(&self, relative: &Path, limit: usize) -> Result<Vec<u8>, String> {
        let path = self.0.join(relative);
        let err = |e| format!("{}: {e}", path.display());
        let canonical = path.canonicalize().map_err(err)?;
        if !canonical.starts_with(&self.0) || !canonical.is_file() {
            return Err(format!("invalid CUDA catalogue file {}", path.display()));
        }
        let mut bytes = Vec::new();
        File::open(canonical)
            .map_err(err)?
            .take((limit + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(err)?;
        if bytes.len() > limit {
            return Err(format!(
                "CUDA catalogue file exceeds limit {}",
                path.display()
            ));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const PTX: &[u8] =
        b".version 8.7\n.target sm_61\n.address_size 64\n.visible .entry sample() { ret; }\n";

    fn read(index: &serde_json::Value, ptx: &[u8], cubin: &[u8]) -> Result<(), String> {
        Catalog::read(&serde_json::to_vec(index).unwrap(), |_, format| {
            Ok(Cow::Borrowed(match format {
                Format::Ptx => ptx,
                Format::Cubin => cubin,
            }))
        })
        .map(|_| ())
    }

    fn manifest() -> serde_json::Value {
        json!({
            "schema": SCHEMA,
            "abi": ABI,
            "target_cc": 61,
            "image_policy": "ptx",
            "families": { "cast": { "sha256": format!("{:x}", Sha256::digest(PTX)) } },
            "recipes": { "an_optional_recipe": { "threads": 32 } }
        })
    }

    #[test]
    fn checks_index_and_ptx_before_admission() {
        let mut index = manifest();
        read(&index, PTX, &[]).unwrap();
        assert!(read(&index, b"tampered", &[]).is_err());
        index["families"]["cast"]["sha256"] = json!(format!("{:x}", Sha256::digest(b"bad\0")));
        assert!(read(&index, b"bad\0", &[]).is_err());
        index = manifest();
        index["target_cc"] = json!(80);
        assert!(read(&index, PTX, &[]).is_err());
        index = manifest();
        index["abi"] = json!("another ABI");
        assert!(read(&index, PTX, &[]).is_err());
        index = manifest();
        index["families"] = json!({ "../cast": index["families"]["cast"] });
        assert!(read(&index, PTX, &[]).is_err());
    }

    #[test]
    fn checks_cubin_presence_size_and_hash() {
        let mut index = manifest();
        let mut cubin = [0; 64];
        cubin[..4].copy_from_slice(b"\x7fELF");
        index["image_policy"] = json!("cubin-preferred");
        assert!(read(&index, PTX, &cubin).is_err());
        index["families"]["cast"]["cubin"] = json!({
            "sha256": format!("{:x}", Sha256::digest(cubin)),
            "bytes": cubin.len()
        });
        read(&index, PTX, &cubin).unwrap();
        assert!(read(&index, PTX, &cubin[..63]).is_err());
        cubin[63] = 1;
        assert!(read(&index, PTX, &cubin).is_err());
        index["image_policy"] = json!("ptx");
        assert!(read(&index, PTX, &cubin).is_err());
    }
}
