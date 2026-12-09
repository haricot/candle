#[cfg(feature = "cuda-kernel-catalog")]
#[path = "build/catalog.rs"]
mod catalog;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DKR_EMBED_NATIVE_DIR");
    for cfg in [
        "candle_dkr_sealed",
        "candle_dkr_cubin",
        "candle_dkr_attested",
        "candle_dkr_mmq",
        "candle_dkr_recipes",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    #[cfg(feature = "cuda-kernel-catalog")]
    {
        catalog::embed()
    }
    #[cfg(not(feature = "cuda-kernel-catalog"))]
    {
        if std::env::var_os("DKR_EMBED_NATIVE_DIR").is_some() {
            return Err("DKR_EMBED_NATIVE_DIR requires cuda-kernel-catalog".into());
        }
        Ok(())
    }
}
