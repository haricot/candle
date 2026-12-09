//! Derive the deployment mode from catalogue inputs, not from Cargo aliases.
#[derive(Clone, Copy, Default)]
pub(super) struct Inputs {
    pub native: bool,
    pub cubin: bool,
    pub mmq: bool,
    pub recipes: bool,
    pub attestation: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Deployment {
    pub sealed: bool,
    pub cubin: bool,
    pub attested: bool,
}

impl Deployment {
    pub(super) fn select(input: Inputs) -> Result<Self, &'static str> {
        if !input.native && (input.cubin || input.mmq || input.recipes || input.attestation) {
            return Err("companion catalogue inputs require DKR_EMBED_NATIVE_DIR");
        }
        if input.recipes && !input.mmq {
            return Err("derived kernel recipes require DKR_EMBED_S55_MMQ_DIR");
        }
        if input.attestation && (!input.cubin || !input.recipes) {
            return Err("Cudaforge attestation requires CUBIN and verified neutral recipes");
        }
        Ok(Self {
            sealed: input.native,
            cubin: input.cubin,
            attested: input.attestation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_filesystem_sealed_ptx_cubin_and_attested_deployments() {
        let filesystem = Deployment::select(Inputs::default()).unwrap();
        assert!(!filesystem.sealed && !filesystem.cubin && !filesystem.attested);
        let native = Inputs {
            native: true,
            ..Inputs::default()
        };
        let ptx = Deployment::select(native).unwrap();
        assert!(ptx.sealed && !ptx.cubin && !ptx.attested);
        let cubin = Inputs {
            cubin: true,
            ..native
        };
        let sealed = Deployment::select(cubin).unwrap();
        assert!(sealed.sealed && sealed.cubin && !sealed.attested);
        let bundle = Deployment::select(Inputs {
            mmq: true,
            recipes: true,
            attestation: true,
            ..cubin
        })
        .unwrap();
        assert!(bundle.sealed && bundle.cubin && bundle.attested);
    }

    #[test]
    fn rejects_incomplete_bundles() {
        for input in [
            Inputs {
                cubin: true,
                ..Inputs::default()
            },
            Inputs {
                mmq: true,
                ..Inputs::default()
            },
            Inputs {
                native: true,
                recipes: true,
                ..Inputs::default()
            },
            Inputs {
                native: true,
                cubin: true,
                attestation: true,
                ..Inputs::default()
            },
            Inputs {
                native: true,
                mmq: true,
                recipes: true,
                attestation: true,
                ..Inputs::default()
            },
        ] {
            assert!(Deployment::select(input).is_err());
        }
    }
}
