#[path = "../src/cuda_backend/catalogue_manifest.rs"]
#[allow(dead_code)] // Same metadata module also serves the runtime reader.
mod native;
use native::{Catalogue, Directory, Format, INDEX};
use std::{env, fs, path::PathBuf};

pub(super) fn embed(root: Option<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing Cargo output directory")?);
    for file in [
        "build/catalog.rs",
        "src/cuda_backend/catalogue_manifest.rs",
        "src/cuda_backend/catalogue_recipes.rs",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    let mut image_cases = Vec::new();
    let mut index = "None".to_owned();
    if let Some(root) = root {
        let input = Directory::open(&root)?;
        println!("cargo:rerun-if-changed={}", input.root().display());
        let index_file = input.root().join(INDEX);
        println!("cargo:rerun-if-changed={}", index_file.display());
        let bytes = input.index()?;
        let verified = Catalogue::read(&bytes, |family, format| {
            let path = input.root().join(Directory::image_path(family, format));
            println!("cargo:rerun-if-changed={}", path.display());
            input.image(family, format)
        })?;
        let index_file = out.join(INDEX);
        fs::write(&index_file, bytes)?;
        index = format!("Some(include_bytes!({index_file:?}))");
        for family in verified.inventory.families() {
            let image = &verified.images[family];
            for (format, bytes) in [
                (Format::Ptx, Some(image.ptx.ptx().as_bytes())),
                (
                    Format::Cubin,
                    image.cubin.as_ref().map(|c| c.bytes.as_slice()),
                ),
            ] {
                if let Some(bytes) = bytes {
                    let suffix = format.suffix();
                    let dest = out.join(format!("cuda-catalogue-{family}.{suffix}"));
                    fs::write(&dest, bytes)?;
                    image_cases.push(format!(
                        "({family:?},{suffix:?}) => Some(include_bytes!({dest:?})),"
                    ));
                }
            }
        }
        // Consumers of this cfg only distinguish sealed filesystem access
        // and associated test entry points; policy is in the manifest.
        println!("cargo:rustc-cfg=candle_cuda_catalogue_embedded");
        println!(
            "cargo:warning=CANDLE_CUDA_CATALOG_EMBEDDED=1 packages={}",
            verified.images.len()
        );
    }
    fs::write(
        out.join("cuda_native_embedded.rs"),
        format!(
            "pub(super) const INDEX: Option<&[u8]> = {index};\n\
             pub(super) fn image(name: &str, suffix: &str) -> Option<&'static [u8]> {{\n\
                 match (name, suffix) {{\n{}\n_ => None,\n}}\n}}\n",
            image_cases.join("\n"),
        ),
    )?;
    Ok(())
}
