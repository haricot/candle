//! Historical producer inputs and policy; not part of generic image admission.
const MMQ_ENV: &str = "DKR_EMBED_S55_MMQ_DIR";
const RECIPES_ENV: &str = "DKR_EMBED_S55B_RECIPES_DIR";
const CUDAFORGE_ENV: &str = "DKR_EMBED_S55C_CUDAFORGE_DIR";

use std::path::PathBuf;

#[derive(Default)]
pub(crate) struct Inputs {
    pub mmq: Option<PathBuf>,
    pub recipes: Option<PathBuf>,
    pub attestation: Option<PathBuf>,
}

impl Inputs {
    pub(super) fn from_env() -> Self {
        for name in [MMQ_ENV, RECIPES_ENV, CUDAFORGE_ENV] {
            println!("cargo:rerun-if-env-changed={name}");
        }
        Self {
            mmq: std::env::var_os(MMQ_ENV).map(PathBuf::from),
            recipes: std::env::var_os(RECIPES_ENV).map(PathBuf::from),
            attestation: std::env::var_os(CUDAFORGE_ENV).map(PathBuf::from),
        }
    }

    pub(super) fn validate(&self, native: bool, cubin: bool) -> Result<(), &'static str> {
        if !native && (self.mmq.is_some() || self.recipes.is_some() || self.attestation.is_some()) {
            return Err("companion catalogue inputs require DKR_EMBED_NATIVE_DIR");
        }
        if self.recipes.is_some() && self.mmq.is_none() {
            return Err("derived kernel recipes require DKR_EMBED_S55_MMQ_DIR");
        }
        if self.attestation.is_some() && (!cubin || self.recipes.is_none()) {
            return Err("Cudaforge attestation requires CUBIN and verified neutral recipes");
        }
        Ok(())
    }

    pub(super) fn emit_cfg(&self) {
        for (name, enabled) in [
            ("candle_dkr_mmq", self.mmq.is_some()),
            ("candle_dkr_recipes", self.recipes.is_some()),
            ("candle_dkr_attested", self.attestation.is_some()),
        ] {
            if enabled {
                println!("cargo:rustc-cfg={name}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_deployment_inputs_must_match_their_prerequisites() {
        let mmq = || Some(PathBuf::from("/mmq"));
        let recipes = || Some(PathBuf::from("/recipes"));
        let attestation = || Some(PathBuf::from("/attestation"));
        assert!(Inputs::default().validate(false, false).is_ok());
        let mmq_only = Inputs {
            mmq: mmq(),
            ..Inputs::default()
        };
        assert!(mmq_only.validate(false, false).is_err());
        assert!(mmq_only.validate(true, false).is_ok());
        let recipes_only = Inputs {
            recipes: recipes(),
            ..Inputs::default()
        };
        assert!(recipes_only.validate(true, true).is_err());
        let missing_recipes = Inputs {
            mmq: mmq(),
            attestation: attestation(),
            ..Inputs::default()
        };
        assert!(missing_recipes.validate(true, true).is_err());
        let full = Inputs {
            mmq: mmq(),
            recipes: recipes(),
            attestation: attestation(),
        };
        assert!(full.validate(true, false).is_err());
        assert!(full.validate(true, true).is_ok());
    }
}
