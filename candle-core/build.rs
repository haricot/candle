#[cfg(feature = "cuda-dkr-catalog")]
#[path = "build/catalog.rs"]
mod catalog;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DKR_EMBED_NATIVE_DIR");
    for cfg in [
        "candle_dkr_sealed",
        "candle_dkr_cubin",
        "candle_dkr_attested",
        "candle_dkr_qualified_default",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    #[cfg(feature = "cuda-dkr-catalog")]
    {
        catalog::embed()
    }
    #[cfg(not(feature = "cuda-dkr-catalog"))]
    {
        if std::env::var_os("DKR_EMBED_NATIVE_DIR").is_some() {
            return Err(
                "DKR_EMBED_NATIVE_DIR requires cuda-dkr-catalog (or compatibility cuda-dkr-s31)"
                    .into(),
            );
        }
        Ok(())
    }
}
