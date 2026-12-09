//! Offline conversion, built from the pinned V1 checkout, never linked by Candle.
#![allow(dead_code)]

use candle_kernel_catalog as abi_catalog;
use candle_kernel_catalog::s31 as contract;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    ffi::{OsStr, OsString},
    fs,
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "../../../../candle-core/src/cuda_backend/dkr_cubin_inventory.rs"]
mod cubin_inventory;
#[allow(unused_imports)]
#[path = "../../../../candle-core/src/cuda_backend/dkr_native_catalog.rs"]
mod native_catalog;
#[path = "../../../../candle-core/build/catalog_s31.rs"]
mod v1_companions;

type R<T> = Result<T, Box<dyn Error>>;
const SCHEMA: &str = "CANDLE-CUDA-KERNEL-CATALOG-V2";
const PROFILE: &[u8] = include_bytes!("../../recipes/sm61.json");
const MAX_JSON: usize = 256 * 1024;
const MAX_CUBIN: usize = 32 * 1024 * 1024;
const USAGE: &str = "dkr-s31-migrate --native ABSOLUTE_V1_NATIVE_DIR --out ABSOLUTE_NEW_DIR [--cubins ABSOLUTE_V1_CUBIN_DIR] [--mmq ABSOLUTE_S55A_DIR] [--recipes ABSOLUTE_S55B_DIR] [--attestation ABSOLUTE_S55C_DIR]";

struct Paths {
    native: PathBuf,
    out: PathBuf,
    cubins: Option<PathBuf>,
    mmq: Option<PathBuf>,
    recipes: Option<PathBuf>,
    attestation: Option<PathBuf>,
}

fn read_paths(args: impl IntoIterator<Item = OsString>) -> R<Paths> {
    let mut args = args.into_iter();
    let mut values = std::collections::BTreeMap::new();
    while let Some(key) = args.next() {
        let v = PathBuf::from(args.next().ok_or(USAGE)?);
        if !v.is_absolute() {
            return Err(format!("{} expects an absolute path", key.to_string_lossy()).into());
        }
        let name = match key.to_str() {
            Some(
                s @ ("--native" | "--out" | "--cubins" | "--mmq" | "--recipes" | "--attestation"),
            ) => s.to_owned(),
            _ => return Err(USAGE.into()),
        };
        if values.insert(name, v).is_some() {
            return Err(format!("duplicate argument: {}", key.to_string_lossy()).into());
        }
    }
    let mut directory = |name| -> R<Option<PathBuf>> {
        values
            .remove(name)
            .map(|p| {
                let p = p.canonicalize()?;
                if !p.is_dir() {
                    return Err(
                        format!("expected input directory for {name}: {}", p.display()).into(),
                    );
                }
                Ok(p)
            })
            .transpose()
    };
    let native = directory("--native")?.ok_or(USAGE)?;
    let cubins = directory("--cubins")?;
    let mmq = directory("--mmq")?;
    let recipes = directory("--recipes")?;
    let attestation = directory("--attestation")?;
    let output = values.remove("--out").ok_or(USAGE)?;
    let out = output
        .parent()
        .ok_or("output cannot be a root directory")?
        .canonicalize()?
        .join(
            output
                .file_name()
                .ok_or("output needs a fresh directory name")?,
        );
    match fs::symlink_metadata(&out) {
        Ok(_) => return Err(format!("output already exists: {}", out.display()).into()),
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    if recipes.is_some() && mmq.is_none() {
        return Err("--recipes requires --mmq".into());
    }
    if let Some(attestation) = &attestation {
        let mmq = mmq.as_ref().ok_or("--attestation requires --mmq")?;
        let recipes = recipes.as_ref().ok_or("--attestation requires --recipes")?;
        if cubins.is_none() {
            return Err("--attestation requires --cubins".into());
        }
        if &attestation.join("mmq").canonicalize()? != mmq
            || &attestation.join("recipes").canonicalize()? != recipes
        {
            return Err("MMQ and recipe directories are not the ones in the V1 attestation".into());
        }
    }
    Ok(Paths {
        native,
        out,
        cubins,
        mmq,
        recipes,
        attestation,
    })
}

/// A confined, bounded read. Always validate the exact bytes that will be shipped through
/// the temporary snapshot, never re-read an unchecked file for the final copy.
fn read(root: &Path, relative: &Path, max: usize) -> R<Vec<u8>> {
    let path = root.join(relative).canonicalize()?;
    if !path.starts_with(root) || !path.is_file() {
        return Err(format!("input outside catalogue or not a file: {}", path.display()).into());
    }
    let mut data = Vec::new();
    fs::File::open(&path)?
        .take((max + 1) as u64)
        .read_to_end(&mut data)?;
    if data.len() > max {
        return Err(format!("input exceeds size budget: {}", path.display()).into());
    }
    Ok(data)
}

fn copy(root: &Path, relative: &Path, max: usize, dest: &Path) -> R<()> {
    fs::write(dest, read(root, relative, max)?)?;
    Ok(())
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct TempDirectory(PathBuf, bool);

impl TempDirectory {
    fn new(parent: &Path) -> R<Self> {
        let time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let p = parent.join(format!(".dkr-s31-migrate-{}-{time}", std::process::id()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&p)?;
        Ok(Self(p, true))
    }
}
impl Drop for TempDirectory {
    fn drop(&mut self) {
        if self.1 {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

fn snapshot_manifest(source: Option<&Path>, output: &Path) -> R<Option<PathBuf>> {
    source
        .map(|source| {
            fs::create_dir(output)?;
            copy(
                source,
                Path::new("manifest.json"),
                MAX_JSON,
                &output.join("manifest.json"),
            )?;
            Ok(output.to_owned())
        })
        .transpose()
}

/// Use the legacy writer's parsed/validated MMQ choices, omitting receipt-only fields.
/// For index-only/no-MMQ archives the frozen table is checked against the old formulas.
fn mmq_metadata(v: &Value, companion: bool) -> R<Value> {
    let mut codecs = Map::new();
    for &codec in contract::MMVQ_CODECS {
        let tiles = if companion {
            v["codecs"][codec]["tiles"].clone()
        } else {
            v["codecs"][codec].clone()
        };
        let tiles = tiles.as_array().ok_or("invalid V1 MMQ tiles")?;
        if tiles.len() != 8 {
            return Err("invalid V1 MMQ tile count".into());
        }
        let mut clean = Vec::new();
        for (i, tile) in tiles.iter().enumerate() {
            let (j, shared) = (
                tile["width"].as_u64().ok_or("invalid MMQ width")?,
                tile["shared_bytes"]
                    .as_u64()
                    .ok_or("invalid MMQ shared size")?,
            );
            if !companion
                && (j != ((i + 1) * 8) as u64
                    || Some(shared) != contract::mmq_smem_bytes(codec, j as u32).map(u64::from))
            {
                return Err(format!(
                    "frozen MMQ profile disagrees with V1 default for {codec}/{j}"
                )
                .into());
            }
            clean.push(json!({"width": j, "shared_bytes": shared}));
        }
        codecs.insert(codec.into(), json!({"tiles":clean}));
    }
    let mut dest = Map::new();
    for key in [
        "row_tile",
        "quant_padding",
        "warp",
        "max_shared_bytes",
        "quant_block",
        "matrix_block",
    ] {
        dest.insert(key.into(), v[key].clone());
    }
    // Legacy S5.5a bounded both X grids more strictly than the base selector.
    let x_limit = if companion { 65535 } else { i32::MAX };
    dest.insert("grid_x_limit".into(), json!(x_limit));
    dest.insert("batch_limit".into(), json!(x_limit));
    dest.insert("codecs".into(), Value::Object(codecs));
    let dest = Value::Object(dest);
    if !companion
        && (dest["row_tile"] != 64
            || dest["quant_padding"] != 512
            || dest["warp"] != 32
            || dest["max_shared_bytes"] != 49152
            || dest["quant_block"] != json!([128, 1, 1])
            || dest["matrix_block"] != json!([32, 8, 1]))
    {
        return Err("frozen MMQ profile does not match V1 launch geometry".into());
    }
    Ok(dest)
}

fn default_recipes(catalogue: &native_catalog::NativeCatalog) -> Value {
    let v1 = catalogue.index();
    json!({"fp8":v1["fp8"], "fp4":v1["fp4"], "bf16":v1["bf16"], "routed":v1["routed"]})
}

fn convert(paths: Paths) -> R<()> {
    let scratch = TempDirectory::new(paths.out.parent().expect("checked by read_paths"))?;
    let native = scratch.0.join("native");
    let payload = scratch.0.join("payload");
    let validation = scratch.0.join("validation");
    for dir in [&native, &payload, &validation] {
        fs::create_dir(dir)?;
    }

    let index = Path::new(native_catalog::INDEX);
    match fs::symlink_metadata(paths.native.join(index)) {
        Ok(_) => copy(&paths.native, index, MAX_JSON, &native.join(index))?,
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let catalogue = native_catalog::NativeCatalog::load(&native)?;
    let cc = catalogue.target_cc();

    let cubins = snapshot_manifest(paths.cubins.as_deref(), &scratch.0.join("cubins"))?;
    let cubin_manifest = if let Some(dir) = &cubins {
        let v: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        cubin_inventory::validate_inventory(&v, cc, catalogue.families())?;
        Some(v)
    } else {
        None
    };

    let companion_dir = scratch.0.join("companions");
    fs::create_dir(&companion_dir)?;
    let mmq_dir = snapshot_manifest(paths.mmq.as_deref(), &companion_dir.join("mmq"))?;
    let recipes_dir = snapshot_manifest(paths.recipes.as_deref(), &companion_dir.join("recipes"))?;
    let attestation_dir = if let Some(source) = &paths.attestation {
        copy(
            source,
            Path::new("catalogue.json"),
            MAX_JSON,
            &companion_dir.join("catalogue.json"),
        )?;
        Some(companion_dir)
    } else {
        None
    };

    let mut families = Map::new();
    for name in catalogue.families() {
        let (manifest, ptx) = native_catalog::NativeCatalog::paths(&native, name);
        fs::create_dir(native.join(name))?;
        copy(
            &paths.native,
            Path::new(name).join("manifest.json").as_path(),
            MAX_JSON,
            &manifest,
        )?;
        copy(
            &paths.native,
            Path::new(name).join(format!("{name}.ptx")).as_path(),
            dkr_kernel_registry::MAX_PTX_BYTES,
            &ptx,
        )?;
        let (verified, symbols) = catalogue.read_package(&native, name)?;

        let dest = payload.join(name);
        fs::create_dir(&dest)?;
        fs::write(dest.join(format!("{name}.ptx")), verified.ptx().as_bytes())?;
        let mut row = json!({"sha256":verified.key().sha256()});
        if let Some(symbols) = symbols {
            row["symbols"] = serde_json::to_value(symbols)?;
        }
        if let (Some(manifest), Some(source)) = (&cubin_manifest, &paths.cubins) {
            let b = read(
                source,
                &Path::new("cubins").join(format!("{name}.cubin")),
                MAX_CUBIN,
            )?;
            let rec = &manifest["families"][name];
            if rec["ptx_sha256"].as_str() != Some(verified.key().sha256()) {
                return Err(format!("V1 CUBIN/PTX provenance mismatch: {name}").into());
            }
            let digest = sha(&b);
            if b.len() < 64
                || !b.starts_with(b"\x7fELF")
                || rec["cubin_bytes"].as_u64() != Some(b.len() as u64)
                || rec["cubin_sha256"].as_str() != Some(&digest)
            {
                return Err(format!("V1 CUBIN digest, size, or ELF magic mismatch: {name}").into());
            }
            fs::write(dest.join(format!("{name}.cubin")), &b)?;
            row["cubin"] = json!({"sha256":digest,"bytes":b.len()});
        }
        families.insert(name.to_owned(), row);
    }

    // Reuse the pinned Candle V1 checks on the immutable snapshot. The standalone
    // process is single-threaded; no ambient settings can select a different receipt.
    for (name, value) in [
        ("DKR_EMBED_S55_MMQ_DIR", mmq_dir.as_deref()),
        ("DKR_EMBED_S55B_RECIPES_DIR", recipes_dir.as_deref()),
        ("DKR_EMBED_S55C_CUDAFORGE_DIR", attestation_dir.as_deref()),
    ] {
        match value {
            Some(p) => env::set_var(name, p),
            None => env::remove_var(name),
        }
    }
    let legacy_inputs = v1_companions::configure(true, cubins.is_some())?;
    v1_companions::embed(
        &validation,
        &native,
        &legacy_inputs,
        cubins.as_deref(),
        cc,
        families.len(),
    )?;

    let profile: Value = serde_json::from_slice(PROFILE)?;
    let recipes = if let Some(dir) = recipes_dir {
        let v: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        v["recipes"].clone()
    } else {
        default_recipes(&catalogue)
    };
    let mmq = if let Some(dir) = mmq_dir {
        let v: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        mmq_metadata(&v, true)?
    } else {
        mmq_metadata(&profile["mmq"], false)?
    };
    let policy = match (cubins.is_some(), attestation_dir.is_some()) {
        (true, true) => "cubin-preferred",
        (true, false) => "cubin-only",
        (false, _) => "ptx",
    };
    let v2 = json!({
        "schema":SCHEMA, "abi":dkr_kernel_registry::NATIVE_ABI, "target_cc":cc,
        "image_policy":policy,"families":families,"recipes":recipes,"mmq":mmq
    });
    let text = serde_json::to_string_pretty(&v2)? + "\n";
    // Create exclusively (does not follow a pre-existing directory or symlink).
    // Only the last write installs the index; an incomplete export is never admissible.
    fs::create_dir(&paths.out)?;
    let mut guard = TempDirectory(paths.out.clone(), true);
    for name in catalogue.families() {
        fs::rename(payload.join(name), paths.out.join(name))?;
    }
    // A rename keeps even the short window at publication atomic for readers.
    fs::write(payload.join(index), text.as_bytes())?;
    fs::rename(payload.join(index), paths.out.join(index))?;
    guard.1 = false;
    println!(
        "CANDLE_CUDA_CATALOG_MIGRATED target=sm{cc} modules={} policy={policy} index_sha256={}",
        catalogue.families().len(),
        sha(text.as_bytes())
    );
    Ok(())
}

fn main() -> R<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args == [OsStr::new("--help")] {
        println!("{USAGE}");
        return Ok(());
    }
    convert(read_paths(args)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_profile_matches_the_v1_default_recipes_and_geometry() -> R<()> {
        let v1 = native_catalog::NativeCatalog::legacy();
        let profile: Value = serde_json::from_slice(PROFILE)?;
        assert_eq!(profile["recipes"], default_recipes(&v1));
        let metadata = mmq_metadata(&profile["mmq"], false)?;
        for codec in contract::MMVQ_CODECS {
            let tiles = metadata["codecs"][codec]["tiles"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| dkr_kernel_registry::mmq_recipe::MmqTile {
                    width: t["width"].as_u64().unwrap() as u32,
                    shared_bytes: t["shared_bytes"].as_u64().unwrap() as u32,
                })
                .collect::<Vec<_>>();
            // This oracle covers standard launch shapes and shared memory
            // pressure; separate rejection tests cover excessive geometries.
            let tiles = Box::leak(tiles.into_boxed_slice());
            let codecs = Box::leak(Box::new([dkr_kernel_registry::mmq_recipe::MmqCodec {
                name: codec,
                tiles,
            }]));
            let recipe = dkr_kernel_registry::mmq_recipe::MmqRecipe {
                row_tile: 64,
                quant_padding: 512,
                warp: 32,
                max_shared_bytes: 49152,
                quant_block: (128, 1, 1),
                matrix_block: (32, 8, 1),
                codecs,
            };
            for rows in [1, 63, 64, 65, 129, 512, 1024] {
                for batch in [1, 8, 9, 16, 24, 32, 64, 65, 128, 512, 1024] {
                    for shared in [8_192, 16_384, 32_768, 48_000, 65_536] {
                        let historical =
                            v1.recipe.mmq_geometry(codec, rows, batch, 1024, 32, shared);
                        let generic = recipe.select(codec, rows, batch, 1024, 32, shared);
                        match (historical, generic) {
                            (Ok(a), Ok(b)) => assert_eq!(a,b,"{codec}/{rows}/{batch}/{shared}"),
                            (Err(_), Err(_)) => (),
                            (a,b) => panic!("selection differs for {codec}/{rows}/{batch}/{shared}: {a:?}, {b:?}"),
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn arguments_do_not_allow_ambiguous_destinations_or_receipts() -> R<()> {
        let root = TempDirectory::new(&env::temp_dir().canonicalize()?)?;
        let native = root.0.join("native");
        let target = root.0.join("new");
        fs::create_dir(&native)?;
        let base = [
            OsString::from("--native"),
            native.into_os_string(),
            OsString::from("--out"),
            target.clone().into_os_string(),
        ];
        assert!(read_paths(base.clone()).is_ok());
        let mut duplicate = base.clone().to_vec();
        duplicate.extend([OsString::from("--out"), target.clone().into_os_string()]);
        assert!(read_paths(duplicate).is_err());
        let mut partial = base.clone().to_vec();
        partial.extend([OsString::from("--recipes"), root.0.clone().into_os_string()]);
        assert!(read_paths(partial).is_err());
        fs::create_dir(target)?;
        assert!(read_paths(base).is_err());
        Ok(())
    }
}
