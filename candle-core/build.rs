fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "cuda-kernel-catalog")]
    if let Err(err) = embed_cuda_catalog() {
        panic!("CUDA catalogue embedding failed: {err}");
    }
}

#[cfg(feature = "cuda-kernel-catalog")]
fn embed_cuda_catalog() -> Result<(), Box<dyn std::error::Error>> {
    use candle_kernel_catalog::{Catalog, Directory, Format, INDEX};
    use std::{env, fs, path::PathBuf};

    const EMBED_DIR: &str = "CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR";
    println!("cargo:rerun-if-env-changed={EMBED_DIR}");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut cases = String::new();
    let mut index = "None".to_owned();
    if let Some(path) = env::var_os(EMBED_DIR) {
        let path = PathBuf::from(path);
        let dir = Directory::open(&path)?;
        println!("cargo:rerun-if-changed={}", path.display());
        println!(
            "cargo:rerun-if-changed={}",
            dir.root().join(INDEX).display()
        );
        let bytes = dir.index()?;
        let verified = Catalog::read(&bytes, |family, format| {
            let path = dir.root().join(format.path(family));
            println!("cargo:rerun-if-changed={}", path.display());
            dir.image(family, format)
        })?;
        let index_path = out.join(INDEX);
        fs::write(&index_path, bytes)?;
        index = format!("Some(include_bytes!({index_path:?}))");
        for (family, image) in verified.images() {
            for (format, bytes) in [
                (Format::Ptx, Some(image.ptx().as_bytes())),
                (Format::Cubin, image.cubin()),
            ] {
                if let Some(bytes) = bytes {
                    let ext = format.extension();
                    let dest = out.join(format!("{family}.{ext}"));
                    fs::write(&dest, bytes)?;
                    cases.push_str(&format!(
                        "({family:?}, {ext:?}) => Some(include_bytes!({dest:?})),\n"
                    ));
                }
            }
        }
        println!(
            "cargo:warning=Embedded CUDA catalogue with {} families for sm{}",
            verified.images().len(),
            verified.target_cc()
        );
    }
    fs::write(
        out.join("cuda_catalog.rs"),
        format!(
            "pub(super) const INDEX: Option<&[u8]> = {index};\n\
             pub(super) fn image(family: &str, ext: &str) -> Option<&'static [u8]> {{\n\
                 match (family, ext) {{\n{cases}_ => None,\n}}\n}}\n"
        ),
    )?;
    Ok(())
}
