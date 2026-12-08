//! CPU-only fixture for producer transport/provenance, not CUDA qualification.
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const PROFILE: &[u8] = include_bytes!("../recipes/sm61.json");

struct ScratchDir(PathBuf);
impl ScratchDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dkr-portable-producer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn invoke(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dkr-cudaforge-catalog"))
        .args(args)
        .output()
        .unwrap()
}

fn passed(output: Output) -> Output {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn write_json(path: &Path, value: &Value) -> Vec<u8> {
    let bytes = serde_json::to_vec(value).unwrap();
    fs::write(path, &bytes).unwrap();
    bytes
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn detached_profile_preserves_v1_identity_and_rejects_edits() {
    let tmp = ScratchDir::new();
    let exe = tmp.0.join("dkr-producer");
    fs::copy(env!("CARGO_BIN_EXE_dkr-cudaforge-catalog"), &exe).unwrap();
    let stdout = passed(
        Command::new(exe)
            .current_dir(&tmp.0)
            .arg("--print-profile")
            .output()
            .unwrap(),
    )
    .stdout;
    assert_eq!(stdout, PROFILE);
    assert_eq!(
        sha(&stdout),
        "0ecc51c1809986bed1a48b588d493db3837eba695ee0ae0048441619c887c8f0"
    );

    let profile = tmp.0.join("profile.json");
    fs::write(&profile, &stdout).unwrap();
    let self_test = [Path::new("--self-test"), Path::new("--profile"), &profile];
    passed(invoke(&self_test));

    let mut edited = stdout;
    edited.push(b'\n'); // Same JSON semantics, different qualification identity.
    fs::write(&profile, edited).unwrap();
    let failed = invoke(&self_test);
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("unqualified V1 recipe profile"));
}

#[test]
fn relocating_sealed_payload_keeps_bundle_identity_and_rechecks_bytes() {
    let tmp = ScratchDir::new();
    let old = tmp.0.join("original");
    let new = tmp.0.join("relocated");
    let images = tmp.0.join("images");
    let seal = tmp.0.join("seal.json");
    let profile_path = tmp.0.join("profile.json");
    let profile: Value = serde_json::from_slice(PROFILE).unwrap();
    fs::write(&profile_path, PROFILE).unwrap();
    fs::create_dir(&old).unwrap();
    fs::create_dir_all(images.join("cubins")).unwrap();
    // Only the producer's manifest checks are exercised: no image gets run
    // or passed to the runtime. In particular these ELF stubs are not CUBINs.
    let mut families: BTreeMap<String, BTreeSet<String>> = [
        "affine",
        "binary",
        "cast",
        "conv",
        "fill",
        "indexing",
        "mmvq_gguf",
        "mmq_quantize",
        "moe_gguf",
        "moe_simt_f16",
        "quantized",
        "reduce",
        "sort",
        "ternary",
        "unary",
    ]
    .into_iter()
    .map(|name| (name.to_owned(), BTreeSet::from(["fixture".into()])))
    .collect();
    let recipes = &profile["recipes"];
    for (recipe, keys) in [
        (
            "fp8",
            &[
                "simt_gemv",
                "simt_prefill",
                "dp4a_gemv",
                "dp4a_prefill",
                "quantize",
            ][..],
        ),
        (
            "fp4",
            &[
                "scalar",
                "cast",
                "quantize",
                "reference",
                "tiled",
                "mx_mat",
                "mx_moe",
            ][..],
        ),
    ] {
        for key in keys {
            families
                .get_mut("quantized")
                .unwrap()
                .insert(recipes[recipe][key].as_str().unwrap().into());
        }
    }
    for name in recipes["fp4"]["mx_vec"].as_array().unwrap() {
        families
            .get_mut("quantized")
            .unwrap()
            .insert(name.as_str().unwrap().into());
    }
    for key in ["cast_to_f32", "cast_from_f32"] {
        families
            .get_mut("cast")
            .unwrap()
            .insert(recipes["bf16"][key].as_str().unwrap().into());
    }
    let mut mmq_maps = BTreeMap::new();
    for codec in profile["mmq"]["codecs"].as_object().unwrap().keys() {
        let family = format!("mmq_instance_{codec}");
        let mut entries = BTreeMap::new();
        let mut symbols = BTreeSet::new();
        for width in (8..=64).step_by(8) {
            for checked in [0, 1] {
                let name = format!("tile_{width}_{checked}");
                symbols.insert(name.clone());
                entries.insert(format!("{width}:{checked}"), name);
            }
        }
        families.insert(family.clone(), symbols);
        mmq_maps.insert(family, entries);
    }

    fs::write(old.join("native-catalog.json"), b"fixture index").unwrap();
    let mut packages = Map::new();
    let mut image_rows = Map::new();
    for (family, symbols) in families {
        let dir = old.join(&family);
        fs::create_dir(&dir).unwrap();
        let ptx: String = symbols
            .iter()
            .map(|name| format!(".visible .entry {name}() {{ ret; }}\n"))
            .collect();
        fs::write(dir.join(format!("{family}.ptx")), ptx.as_bytes()).unwrap();
        let manifest = write_json(
            &dir.join("manifest.json"),
            &json!({"mmq_entries":mmq_maps.get(&family)}),
        );
        let cubin = b"\x7fELF synthetic producer fixture";
        fs::write(images.join("cubins").join(format!("{family}.cubin")), cubin).unwrap();
        let ptx_sha = sha(ptx.as_bytes());
        packages.insert(
            family.clone(),
            json!({
                "manifest_sha256":sha(&manifest), "ptx_sha256":ptx_sha
            }),
        );
        image_rows.insert(
            family,
            json!({
                "target_cc":61, "ptx_sha256":ptx_sha, "cubin_sha256":sha(cubin),
                "cubin_bytes":cubin.len()
            }),
        );
    }
    let seal_bytes = write_json(
        &seal,
        &json!({
            "schema":"CANDLE-DKR-R124-S51-SEAL-V1", "source_baseline":profile["source_baseline"],
            "catalogue":old, "catalogue_inventory":{"packages":packages, "index_sha256":sha(b"fixture index")}
        }),
    );
    write_json(
        &images.join("manifest.json"),
        &json!({
            "schema":"CANDLE-DKR-R124-S54B-CUBIN-V1", "target_cc":61, "families":image_rows
        }),
    );

    let run = |out: &Path, detached: bool| {
        let mut args = vec![
            Path::new("--seal"),
            &seal,
            Path::new("--cubins"),
            &images,
            Path::new("--out"),
            out,
        ];
        if detached {
            args.extend([
                Path::new("--profile"),
                &profile_path,
                Path::new("--catalogue"),
                &new,
            ]);
        }
        invoke(&args)
    };

    let first = tmp.0.join("first");
    let second = tmp.0.join("second");
    passed(run(&first, false));
    fs::rename(&old, &new).unwrap();
    passed(run(&second, true));
    for name in [
        "catalogue.json",
        "mmq/manifest.json",
        "recipes/manifest.json",
    ] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(second.join(name)).unwrap()
        );
    }
    assert_eq!(seal_bytes, fs::read(&seal).unwrap());

    fs::write(new.join("cast/cast.ptx"), b"changed").unwrap();
    let failed_output = tmp.0.join("must-not-exist");
    let failed = run(&failed_output, true);
    assert!(!failed.status.success());
    assert!(!failed_output.exists());
    assert!(
        String::from_utf8_lossy(&failed.stderr).contains("sealed native package modified: cast")
    );
}
