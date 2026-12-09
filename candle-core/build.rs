#[cfg(feature = "cuda-kernel-catalog")]
#[path = "build/catalog.rs"]
mod catalog;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const EMBED: &str = "CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR";
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed={EMBED}");
    println!("cargo:rustc-check-cfg=cfg(candle_cuda_catalogue_embedded)");
    // Refuse to silently ignore a legacy path and produce a different build.
    for old in [
        "DKR_EMBED_NATIVE_DIR",
        "DKR_EMBED_CUBIN_DIR",
        "DKR_EMBED_S55_MMQ_DIR",
        "DKR_EMBED_S55B_RECIPES_DIR",
        "DKR_EMBED_S55C_CUDAFORGE_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={old}");
        if std::env::var_os(old).is_some() {
            return Err(format!(
                "{old} is no longer supported; convert the bundle and use {EMBED}"
            )
            .into());
        }
    }
    let root = std::env::var_os(EMBED);
    #[cfg(feature = "cuda-kernel-catalog")]
    {
        catalog::embed(root.map(std::path::PathBuf::from))
    }
    #[cfg(not(feature = "cuda-kernel-catalog"))]
    {
        if root.is_some() {
            return Err(format!("{EMBED} requires cuda-kernel-catalog").into());
        }
        Ok(())
    }
}
