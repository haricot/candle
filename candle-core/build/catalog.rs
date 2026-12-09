use candle_kernel_catalog as abi_catalog;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

#[path = "../src/cuda_backend/dkr_catalog_build_policy.rs"]
mod catalog_build_policy;
#[path = "../src/cuda_backend/dkr_cubin_inventory.rs"]
mod cubin_inventory;
#[path = "../src/cuda_backend/dkr_native_catalog.rs"]
mod native_catalog;
#[path = "catalog_s31.rs"]
mod s31_companions;

const EMBED_ENV: &str = "DKR_EMBED_NATIVE_DIR";
const CUBIN_ENV: &str = "DKR_EMBED_CUBIN_DIR";
const MAX_CUBIN_BYTES: usize = 32 * 1024 * 1024;

pub(super) fn embed() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed={CUBIN_ENV}");
    let native_root = env::var_os(EMBED_ENV).map(PathBuf::from);
    let cubin_root = env::var_os(CUBIN_ENV).map(PathBuf::from);
    let strict = native_root.is_some();
    let cubin_enabled = cubin_root.is_some();
    catalog_build_policy::validate_image_inputs(strict, cubin_enabled)?;
    let companions = s31_companions::configure(strict, cubin_enabled)?;
    for (name, enabled) in [
        ("candle_dkr_sealed", strict),
        ("candle_dkr_cubin", cubin_enabled),
    ] {
        if enabled {
            println!("cargo:rustc-cfg={name}");
        }
    }
    println!("cargo:rerun-if-changed=build/catalog.rs");
    println!("cargo:rerun-if-changed=src/cuda_backend/dkr_cubin_inventory.rs");
    println!("cargo:rerun-if-changed=src/cuda_backend/dkr_catalog_build_policy.rs");
    println!("cargo:rerun-if-changed=src/cuda_backend/dkr_native_catalog/s31_v1_packages.rs");
    println!("cargo:rerun-if-changed=src/cuda_backend/dkr_native_catalog/s31_v1.rs");
    println!("cargo:rerun-if-changed=src/cuda_backend/dkr_native_catalog.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut rows = Vec::new();
    let mut cubin_rows = Vec::new();
    let cubin_input = if let Some(p) = cubin_root {
        if !p.is_absolute() {
            return Err("DKR_EMBED_CUBIN_DIR must be absolute".into());
        }
        let dir = p.canonicalize()?;
        if !dir.is_dir() {
            return Err("CUBIN input must be a directory".into());
        }
        let mf = dir.join("manifest.json");
        println!("cargo:rerun-if-changed={}", mf.display());
        let bytes = fs::read(&mf)?;
        if bytes.len() > 256 * 1024 {
            return Err("CUBIN manifest too large".into());
        }
        let v: serde_json::Value = serde_json::from_slice(&bytes)?;
        Some((dir, v))
    } else {
        None
    };
    let mut catalog_target = None;
    let mut companion_profile = None;
    let mut families = Vec::new();
    let mut root_literal = "None".to_owned();
    let mut recipe_literal = "None".to_owned();
    let mut fp8_literal = "None".to_owned();
    let mut fp4_literal = "None".to_owned();
    let mut bf16_literal = "None".to_owned();
    let mut routed_literal = "None".to_owned();
    if let Some(root) = native_root {
        if strict && !root.is_absolute() {
            return Err(
                "DKR_EMBED_NATIVE_DIR must be absolute in sealed CUDA catalogue mode".into(),
            );
        }
        let root = root.canonicalize()?;
        root_literal = format!("Some({:?})", root.to_str().ok_or("non-UTF8 embedded path")?);
        // Watch the directory as well, so adding an index invalidates a legacy build.
        println!("cargo:rerun-if-changed={}", root.display());
        let catalog = native_catalog::NativeCatalog::load(&root)?;
        catalog_target = Some(catalog.target_cc());
        companion_profile = Some((catalog.recipe, root.clone()));
        families.extend(catalog.families().iter().cloned());
        if let Some((_, manifest)) = &cubin_input {
            cubin_inventory::validate_inventory(manifest, catalog.target_cc(), catalog.families())?;
        }
        recipe_literal = format!("Some({:?})", catalog.recipe.id());
        fp8_literal = format!("Some({:?})", catalog.recipe.fp8());
        fp4_literal = format!("Some({:?})", catalog.recipe.fp4());
        routed_literal = format!("Some({:?})", catalog.recipe.routed());
        let bf16 = catalog.recipe.bf16();
        bf16_literal = format!(
            "Some(Bf16Recipe {{ matmul: bf16_recipe::Bf16MatmulRoute::{:?}, cast_to_f32: {:?}, cast_from_f32: {:?} }})",
            bf16.matmul, bf16.cast_to_f32, bf16.cast_from_f32
        );
        for name in catalog.families() {
            let (manifest, artifact) = native_catalog::NativeCatalog::paths(&root, name);
            println!("cargo:rerun-if-changed={}", manifest.display());
            println!("cargo:rerun-if-changed={}", artifact.display());
            let (verified, symbols) = catalog.read_package(&root, name)?;
            let copy = out.join(format!("dkr-native-{name}.ptx"));
            fs::write(&copy, verified.ptx())?;
            let entries = verified
                .entry_names()
                .map(|s| format!("{s:?}.into()"))
                .collect::<Vec<_>>()
                .join(",");
            let symbols = symbols
                .map(|pairs| {
                    let pairs = pairs
                        .iter()
                        .map(|(k, v)| format!("({k:?}.into(),{v:?}.into())"))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("Some([{pairs}].into_iter().collect())")
                })
                .unwrap_or("None".into());
            rows.push(format!(
                "({name:?}, VerifiedArtifact::from_build_verified(include_str!({copy:?}), {}, {:?}, \
                 vec![{entries}]), {symbols})", verified.key().target_cc(), verified.key().sha256()
            ));
            if let Some((cubin_root, cubin_index)) = &cubin_input {
                let rec = &cubin_index["families"][name.as_str()];
                if rec["ptx_sha256"].as_str() != Some(verified.key().sha256()) {
                    return Err(format!("CUBIN {name} target/PTX provenance mismatch").into());
                }
                let image_path = cubin_root.join("cubins").join(format!("{name}.cubin"));
                let resolved = image_path.canonicalize()?;
                if !resolved.starts_with(cubin_root) || !resolved.is_file() {
                    return Err(format!("CUBIN outside qualified input directory: {name}").into());
                }
                println!("cargo:rerun-if-changed={}", resolved.display());
                let data = fs::read(&resolved)?;
                if data.len() < 64 || data.len() > MAX_CUBIN_BYTES || !data.starts_with(b"\x7fELF")
                {
                    return Err(format!("CUBIN {name} is not an acceptable ELF image").into());
                }
                let image_sha = format!("{:x}", Sha256::digest(&data));
                if rec["cubin_sha256"].as_str() != Some(image_sha.as_str())
                    || rec["cubin_bytes"].as_u64() != Some(data.len() as u64)
                {
                    return Err(format!("CUBIN {name} digest/size mismatch").into());
                }
                let dest = out.join(format!("dkr-native-{name}.cubin"));
                fs::write(&dest, data)?;
                cubin_rows.push(format!(
                    "({name:?}, include_bytes!({dest:?}) as &'static [u8], {image_sha:?}, {}, {:?})",
                    verified.key().target_cc(), verified.key().sha256()
                ));
            }
        }
    }
    match companion_profile {
        Some((native_catalog::NativeRecipe::S31NativeV1, root)) => s31_companions::embed(
            &out,
            &root,
            &companions,
            cubin_input.as_ref().map(|(dir, _)| dir.as_path()),
            catalog_target.ok_or("missing native catalogue target")?,
            rows.len(),
        )?,
        None => s31_companions::emit_missing_tables(&out, false, false)?,
    }
    if cubin_enabled {
        assert_eq!(cubin_rows.len(), rows.len(), "incomplete CUBIN inventory");
        println!(
            "cargo:warning=CANDLE_DKR_CUBIN_EMBEDDED=1 packages={}",
            cubin_rows.len()
        );
    }
    if strict {
        if rows.is_empty() {
            return Err("empty embedded catalogue".into());
        }
        println!(
            "cargo:warning=CANDLE_DKR_EMBEDDED_REQUIRED=1 packages={}",
            rows.len()
        );
    }
    fs::write(
        out.join("dkr_native_embedded.rs"),
        format!(
            "pub const ROOT: Option<&str> = {root_literal};\n\
         pub const TARGET: Option<u32> = {catalog_target:?};\n\
         pub const FAMILIES: &[&str] = &{families:?};\n\
         pub const RECIPE: Option<&str> = {recipe_literal};\n\
         pub const FP8_RECIPE: Option<Fp8Recipe> = {fp8_literal};\n\
         pub const FP4_RECIPE: Option<Fp4Recipe> = {fp4_literal};\n\
         pub const BF16_RECIPE: Option<Bf16Recipe> = {bf16_literal};\n\
         pub const ROUTED_RECIPE: Option<RoutedRecipe> = {routed_literal};\n\
         pub fn modules() -> Vec<(&'static str, VerifiedArtifact, \
         Option<std::collections::BTreeMap<String,String>>)> {{ vec![{}] }}\n\
         pub fn cubins() -> Vec<(&'static str, &'static [u8], &'static str, u32, &'static str)> {{ vec![{}] }}\n",
            rows.join(",\n"), cubin_rows.join(",\n")
        ),
    )?;
    Ok(())
}
