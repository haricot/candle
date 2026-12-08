//! S5.5c: offline, Cudaforge-backed native recipe catalogue producer.
//!
//! No CUDA compiler is run. Frozen V1 qualification bytes can come from the
//! built-in profile or a detached file; Candle consumes sealed derived manifests.
//! PTX, CUBIN, S5.1 receipts and historical S5.5a/b outputs stay unchanged.
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

type R<T> = Result<T, Box<dyn Error>>;

// The V1 consumer also pins these exact bytes. Accepting a modified profile
// would create a bundle that advertises V1 but that Candle cannot admit.
const V1_SPEC_BYTES: &[u8] = include_bytes!("../../recipes/sm61.json");
const V1_SPEC_SHA256: &str = "0ecc51c1809986bed1a48b588d493db3837eba695ee0ae0048441619c887c8f0";

const SPEC_SCHEMA: &str = "DKR-CUDAFORGE-RECIPE-SPEC-V1";
const SEAL_SCHEMA: &str = "CANDLE-DKR-R124-S51-SEAL-V1";
const MMQ_SCHEMA: &str = "CANDLE-DKR-R124-S55A-MMQ-LAUNCH-V1";
const RECIPES_SCHEMA: &str = "CANDLE-DKR-R124-S55B-LAUNCH-V1";
const CUBIN_SCHEMA: &str = "CANDLE-DKR-R124-S54B-CUBIN-V1";
const BUNDLE_SCHEMA: &str = "CANDLE-DKR-R124-S55C-CUDAFORGE-CATALOG-V1";
const MAX_JSON_BYTES: u64 = 1024 * 1024;
const MAX_PTX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CUBIN_BYTES: u64 = 32 * 1024 * 1024;
const CODECS: &[&str] = &[
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0",
    "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
];
const DEPENDENCIES: &[&str] = &[
    "quantized", "cast", "mmvq_gguf", "moe_simt_f16", "moe_gguf",
];

fn read_limited(path: &Path, max: u64) -> R<Vec<u8>> {
    if !path.is_file() { return Err(format!("missing required file: {}", path.display()).into()); }
    let mut input = fs::File::open(path)?.take(max + 1);
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(format!("input exceeds byte limit: {}", path.display()).into());
    }
    Ok(bytes)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_json(path: &Path) -> R<(Value, Vec<u8>)> {
    let bytes = read_limited(path, MAX_JSON_BYTES)?;
    let value = serde_json::from_slice(&bytes)?;
    Ok((value, bytes))
}

fn field<'a>(v: &'a Value, key: &str) -> R<&'a str> {
    v[key].as_str().ok_or_else(|| format!("missing string field {key}").into())
}

fn object<'a>(v: &'a Value, name: &str) -> R<&'a Map<String, Value>> {
    v.as_object().ok_or_else(|| format!("missing object: {name}").into())
}

fn equal(actual: &Value, expected: &Value, description: &str) -> R<()> {
    if actual != expected {
        return Err(format!("S5.5c: mismatch in {description}").into());
    }
    Ok(())
}

fn source_symbols(ptx: &str) -> BTreeSet<&str> {
    ptx.lines()
        .filter_map(|line| line.split_once(".entry"))
        .filter_map(|(_, after)| {
            let symbol = after.trim_start()
                .split(|ch: char| ch == '(' || ch.is_whitespace()).next()?;
            (!symbol.is_empty()).then_some(symbol)
        })
        .collect()
}

fn check_entry(symbols: &BTreeSet<&str>, recipe: &Value, key: &str) -> R<()> {
    let symbol = field(recipe, key)?;
    if !symbols.contains(symbol) {
        return Err(format!("missing qualified PTX symbol: {key}={symbol}").into());
    }
    Ok(())
}

fn load_profile(path: Option<&Path>) -> R<(Value, Vec<u8>, u32)> {
    let bytes = match path {
        Some(path) => read_limited(path, MAX_JSON_BYTES)?,
        None => V1_SPEC_BYTES.to_vec(),
    };
    if digest(&bytes) != V1_SPEC_SHA256 {
        return Err("unqualified V1 recipe profile: expected the frozen SM61 bytes".into());
    }
    let spec = serde_json::from_slice(&bytes)?;
    let cc = validate_recipe_spec(&spec)?;
    Ok((spec, bytes, cc))
}

fn validate_recipe_spec(spec: &Value) -> R<u32> {
    if spec["schema"] != SPEC_SCHEMA { return Err("unsupported Cudaforge recipe spec".into()); }
    let cc = spec["target_cc"].as_u64()
        .and_then(|cc| u32::try_from(cc).ok()).ok_or("invalid target compute capability")?;
    if cc != 61 { return Err("this frozen producer profile is only qualified on sm61".into()); }
    if field(spec, "source_baseline")?.len() != 40 {
        return Err("invalid qualified source baseline".into());
    }
    // Check Cudaforge's target selection without invoking NVCC/ptxas.
    let selected = cudaforge::KernelBuilder::new()
        .compute_cap(cc as usize).get_compute_cap();
    if selected != Some(cc as usize) {
        return Err("Cudaforge compute capability selection changed".into());
    }
    let mmq = &spec["mmq"];
    if mmq["row_tile"] != 64 || mmq["quant_padding"] != 512
        || mmq["warp"] != 32 || mmq["max_shared_bytes"] != 49152
        || mmq["quant_block"] != json!([128,1,1])
        || mmq["matrix_block"] != json!([32,8,1])
    {
        return Err("qualified SM61 MMQ ABI and geometry changed".into());
    }
    let table = object(&mmq["codecs"], "mmq codecs")?;
    if table.len() != CODECS.len() { return Err("incomplete MMQ codec inventory".into()); }
    for &codec in CODECS {
        let tiles = table.get(codec).and_then(Value::as_array)
            .ok_or_else(|| format!("missing MMQ tiles for {codec}"))?;
        if tiles.len() != 8 { return Err(format!("MMQ tile count for {codec}").into()); }
        for (i, entry) in tiles.iter().enumerate() {
            let width = 8 * (i as u64 + 1);
            if entry["width"] != width
                || entry["shared_bytes"].as_u64().is_none_or(|b| b == 0 || b > 49152) {
                return Err(format!("invalid MMQ tile for {codec}/{width}").into());
            }
        }
    }
    let recipes = object(&spec["recipes"], "typed recipes")?;
    if recipes.len() != 4
        || !["fp8", "fp4", "bf16", "routed"].iter().all(|key| recipes.contains_key(*key)) {
        return Err("incomplete four-recipe inventory".into());
    }
    Ok(cc)
}

fn validate_source(
    seal_path: &Path, spec: &Value, catalogue_root: Option<&Path>,
) -> R<(PathBuf, Value, String, Value, String)> {
    let (seal, seal_bytes) = read_json(seal_path)?;
    if seal["schema"] != SEAL_SCHEMA ||
       seal["source_baseline"] != spec["source_baseline"] {
        return Err("S5.1 seal/schema/source baseline mismatch".into());
    }
    // The seal remains byte-for-byte unchanged when transported. An explicit
    // location is only an alternative path to the exact same inventory.
    let sealed_location = Path::new(field(&seal, "catalogue")?);
    let catalogue = catalogue_root.unwrap_or(sealed_location).canonicalize()?;
    let inventory = &seal["catalogue_inventory"];
    let packages = object(&inventory["packages"], "S5.1 family inventory")?;
    if packages.len() != 25 { return Err("S5.1 native family cardinality changed".into()); }
    let index_path = catalogue.join("native-catalog.json");
    let index_sha = if index_path.exists() {
        Some(digest(&read_limited(&index_path, MAX_JSON_BYTES)?))
    } else { None };
    let index_value = match index_sha.as_ref() {
        Some(sha) => Value::String(sha.clone()), None => Value::Null,
    };
    equal(&inventory["index_sha256"], &index_value, "S5.1 optional index state")?;
    for (name, hashes) in packages {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
            return Err(format!("invalid native family name: {name}").into());
        }
        let manifest = read_limited(&catalogue.join(name).join("manifest.json"), MAX_JSON_BYTES)?;
        let ptx = read_limited(&catalogue.join(name).join(format!("{name}.ptx")), MAX_PTX_BYTES)?;
        if hashes["manifest_sha256"] != digest(&manifest)
            || hashes["ptx_sha256"] != digest(&ptx) {
            return Err(format!("sealed native package modified: {name}").into());
        }
    }
    Ok((catalogue, seal, digest(&seal_bytes), index_value,
        if index_sha.is_some() { "present" } else { "legacy-absent" }.to_owned()))
}

fn validate_cubins(
    cubin_dir: &Path, seal: &Value, cc: u32,
) -> R<String> {
    let (manifest, bytes) = read_json(&cubin_dir.join("manifest.json"))?;
    if manifest["schema"] != CUBIN_SCHEMA || manifest["target_cc"] != cc {
        return Err("incompatible CUBIN inventory".into());
    }
    let packages = object(&seal["catalogue_inventory"]["packages"], "sealed packages")?;
    let families = object(&manifest["families"], "CUBIN families")?;
    if families.len() != packages.len() { return Err("missing CUBIN family".into()); }
    for (family, hashes) in packages {
        let row = families.get(family).ok_or("CUBIN family missing from inventory")?;
        if row["target_cc"] != cc || row["ptx_sha256"] != hashes["ptx_sha256"] {
            return Err(format!("CUBIN/PTX target or provenance mismatch: {family}").into());
        }
        let image = read_limited(
            &cubin_dir.join("cubins").join(format!("{family}.cubin")), MAX_CUBIN_BYTES
        )?;
        if !image.starts_with(b"\x7fELF") || row["cubin_sha256"] != digest(&image)
            || row["cubin_bytes"] != image.len() as u64 {
            return Err(format!("CUBIN ELF/digest/size mismatch: {family}").into());
        }
    }
    Ok(digest(&bytes))
}

fn make_manifests(
    spec: &Value, catalogue: &Path, seal: &Value, seal_sha: &str,
    index_sha: &Value, index_mode: &str, cc: u32,
) -> R<(Value, Value)> {
    let packages = object(&seal["catalogue_inventory"]["packages"], "sealed packages")?;
    let mut mmq_rows = Map::new();
    for &codec in CODECS {
        let family = format!("mmq_instance_{codec}");
        let package = packages.get(&family).ok_or("S5.1 MMQ family missing")?;
        let (meta, _) = read_json(&catalogue.join(&family).join("manifest.json"))?;
        let entries = object(&meta["mmq_entries"], "qualified MMQ entries")?;
        if entries.len() != 16 { return Err(format!("MMQ ABI symbol count: {family}").into()); }
        let ptx = read_limited(&catalogue.join(&family).join(format!("{family}.ptx")),MAX_PTX_BYTES)?;
        let text = std::str::from_utf8(&ptx)?;
        let symbols = source_symbols(text);
        for width in (8..=64).step_by(8) {
            for checked in 0..=1 {
                let key = format!("{width}:{checked}");
                let symbol = entries.get(&key).and_then(Value::as_str)
                    .ok_or_else(||format!("MMQ symbol key missing: {family}/{key}"))?;
                if !symbols.contains(symbol) {
                    return Err(format!("MMQ symbol absent from PTX: {family}/{key}").into());
                }
            }
        }
        mmq_rows.insert(codec.to_owned(),json!({
            "family":family,
            "ptx_sha256":package["ptx_sha256"],
            "tiles":spec["mmq"]["codecs"][codec]
        }));
    }
    let mmq = json!({
        "schema":MMQ_SCHEMA, "target_cc":cc,
        "source_seal_sha256":seal_sha,
        "source_index_sha256":index_sha,"source_index_mode":index_mode,
        "row_tile":spec["mmq"]["row_tile"],
        "quant_padding":spec["mmq"]["quant_padding"],
        "warp":spec["mmq"]["warp"],
        "max_shared_bytes":spec["mmq"]["max_shared_bytes"],
        "quant_block":spec["mmq"]["quant_block"],
        "matrix_block":spec["mmq"]["matrix_block"],
        "codecs":mmq_rows
    });

    let mut families = Map::new();
    for &family in DEPENDENCIES {
        let info = packages.get(family).ok_or("S5.1 recipe dependency missing")?;
        families.insert(family.to_owned(),json!({
            "manifest_sha256":info["manifest_sha256"],
            "ptx_sha256":info["ptx_sha256"]
        }));
    }
    let quant_text = std::str::from_utf8(&read_limited(
        &catalogue.join("quantized").join("quantized.ptx"), MAX_PTX_BYTES)?)?.to_owned();
    let cast_text = std::str::from_utf8(&read_limited(
        &catalogue.join("cast").join("cast.ptx"), MAX_PTX_BYTES)?)?.to_owned();
    let quant_symbols = source_symbols(&quant_text);
    let cast_symbols = source_symbols(&cast_text);
    for key in ["simt_gemv","simt_prefill","dp4a_gemv","dp4a_prefill","quantize"] {
        check_entry(&quant_symbols,&spec["recipes"]["fp8"],key)?;
    }
    for key in ["scalar","cast","quantize","reference","tiled","mx_mat","mx_moe"] {
        check_entry(&quant_symbols,&spec["recipes"]["fp4"],key)?;
    }
    let mx = spec["recipes"]["fp4"]["mx_vec"].as_array().ok_or("missing eight MXFP4 entries")?;
    if mx.len()!=8 { return Err("MXFP4 entry count changed".into()); }
    for symbol in mx {
        let symbol=symbol.as_str().ok_or("invalid MXFP4 symbol")?;
        if !quant_symbols.contains(symbol) { return Err(format!("missing MXFP4 symbol {symbol}").into()); }
    }
    for key in ["cast_to_f32","cast_from_f32"] {
        check_entry(&cast_symbols,&spec["recipes"]["bf16"],key)?;
    }
    for family in ["mmvq_gguf","moe_simt_f16","moe_gguf"] {
        let filename = catalogue.join(family).join(format!("{family}.ptx"));
        let ptx = read_limited(&filename, MAX_PTX_BYTES)?;
        if source_symbols(std::str::from_utf8(&ptx)?).is_empty() {
            return Err(format!("routed CUDA symbols missing: {family}").into());
        }
    }
    let recipes = json!({
        "schema":RECIPES_SCHEMA, "target_cc":cc,
        "source_seal_sha256":seal_sha,
        "source_index_sha256":index_sha,"source_index_mode":index_mode,
        "family_provenance":families,
        "recipes":spec["recipes"]
    });
    Ok((mmq,recipes))
}

fn encoded(value: &Value) -> R<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn compare_optional(result: &Value, path: &Option<PathBuf>, label: &str) -> R<()> {
    if let Some(path) = path {
        let (prior, _) = read_json(path)?;
        equal(result, &prior, label)?;
        println!("DKR_R124_S55C_SEMANTIC_PARITY=PASS manifest={label}");
    }
    Ok(())
}

const HELP: &str = "\
Usage:
  dkr-cudaforge-catalog --seal FILE --cubins DIRECTORY --out DIRECTORY
    [--profile FILE] [--catalogue DIRECTORY] [--compare-s55a FILE] [--compare-s55b FILE]
  dkr-cudaforge-catalog --self-test [--profile FILE]
  dkr-cudaforge-catalog --print-profile

V1 accepts only the byte-identical frozen SM61 profile. The output must be a
fresh absolute directory. No CUDA compiler or GPU is used.
";

fn main_inner() -> R<()> {
    let mut args = env::args_os().skip(1);
    let mut options = BTreeMap::<String, PathBuf>::new();
    let mut self_test = false;
    while let Some(flag) = args.next() {
        let name = flag.to_str().ok_or("invalid producer option")?;
        match name {
            "--help" | "-h" | "--print-profile" if options.is_empty() && !self_test && args.len() == 0 => {
                if name == "--print-profile" {
                    let (_, bytes, _) = load_profile(None)?;
                    std::io::stdout().lock().write_all(&bytes)?;
                } else {
                    print!("{HELP}");
                }
                return Ok(());
            }
            "--self-test" if !self_test => self_test = true,
            "--seal" | "--cubins" | "--out" | "--profile" | "--catalogue"
            | "--compare-s55a" | "--compare-s55b" => {
                let value = PathBuf::from(args.next().ok_or("expected option value")?);
                if options.insert(name.to_owned(), value).is_some() {
                    return Err(format!("duplicate producer argument: {name}").into());
                }
            }
            _ => return Err(format!("unknown or incompatible producer argument: {name}").into()),
        }
    }
    let profile = options.remove("--profile");
    let (spec,spec_bytes,cc) = load_profile(profile.as_deref())?;
    if self_test {
        if !options.is_empty() {
            return Err("--self-test only accepts --profile".into());
        }
        assert_eq!(spec["mmq"]["codecs"]["q4_0"][1]["shared_bytes"],13696);
        assert_eq!(spec["mmq"]["codecs"]["q4_k"][4]["shared_bytes"],16064);
        assert_eq!(spec["mmq"]["codecs"]["q2_k"][7]["shared_bytes"],34560);
        println!("DKR_R124_S55C_PRODUCER_SELF_TEST=PASS");
        return Ok(());
    }

    let seal = options.remove("--seal").ok_or("missing --seal")?.canonicalize()?;
    let cubins = options.remove("--cubins").ok_or("missing --cubins")?.canonicalize()?;
    let out = options.remove("--out").ok_or("missing --out")?;
    let override_root = options.remove("--catalogue");
    let compare_mmq = options.remove("--compare-s55a");
    let compare_recipes = options.remove("--compare-s55b");
    if !out.is_absolute() || out.exists() {
        return Err("output must be a fresh absolute directory; historical data cannot be overwritten".into());
    }
    let (catalogue,source,seal_sha,index_sha,index_mode)=validate_source(&seal,&spec,override_root.as_deref())?;
    let cubin_sha=validate_cubins(&cubins,&source,cc)?;
    let (mmq,recipes)=make_manifests(
        &spec,&catalogue,&source,&seal_sha,&index_sha,&index_mode,cc)?;
    compare_optional(&mmq,&compare_mmq,"mmq")?;
    compare_optional(&recipes,&compare_recipes,"recipes")?;
    let mmq_bytes=encoded(&mmq)?;
    let recipes_bytes=encoded(&recipes)?;
    let bundle=json!({
        "schema":BUNDLE_SCHEMA, "producer":"cudaforge", "producer_command":"dkr-cudaforge-catalog",
        "producer_version":env!("CARGO_PKG_VERSION"),
        "target_cc":cc, "family_count":25, "recipe_count":4, "mmq_codec_count":10,
        "source_seal_sha256":seal_sha,
        "source_index_sha256":index_sha, "source_index_mode":index_mode,
        "recipe_spec_sha256":digest(&spec_bytes),
        "mmq_manifest_sha256":digest(&mmq_bytes),
        "recipes_manifest_sha256":digest(&recipes_bytes),
        "cubin_manifest_sha256":cubin_sha
    });
    // Publish only after all input/provenance/parity checks have completed.
    fs::create_dir(&out)?;
    fs::create_dir(out.join("mmq"))?;
    fs::create_dir(out.join("recipes"))?;
    fs::write(out.join("mmq/manifest.json"),&mmq_bytes)?;
    fs::write(out.join("recipes/manifest.json"),&recipes_bytes)?;
    fs::write(out.join("catalogue.json"),encoded(&bundle)?)?;
    println!("DKR_R124_S55C_PRODUCER=PASS backend=cudaforge target=sm{cc}");
    println!("DKR_R124_S55C_CATALOGUE=PASS families=25 codecs=10 recipes=4");
    println!("DKR_R124_S55C_CATALOGUE_PATH={}",out.join("catalogue.json").display());
    Ok(())
}

fn main() {
    if let Err(e)=main_inner() {
        eprintln!("DKR_R124_S55C_PRODUCER_FAIL: {e}");
        std::process::exit(1);
    }
}
