//! Translate explicit compatibility flags and bundle inputs into deployment policy.
#[derive(Clone, Copy, Default)]
pub(super) struct Inputs {
    pub unified: bool,
    pub legacy_sealed: bool,
    pub legacy_cubin: bool,
    pub legacy_attested: bool,
    pub legacy_qualified_default: bool,
    pub cubin_input: bool,
    pub attestation_input: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Deployment {
    pub sealed: bool,
    pub cubin: bool,
    pub attested: bool,
    pub qualified_default: bool,
}

impl Deployment {
    pub(super) fn select(input: Inputs) -> Self {
        let bundle = input.unified && input.attestation_input;
        let cubin = input.legacy_cubin || (input.unified && input.cubin_input) || bundle;
        Self {
            sealed: input.legacy_sealed || cubin,
            cubin,
            attested: input.legacy_attested || bundle,
            qualified_default: input.legacy_qualified_default || bundle,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrelated_cuda_build_ignores_catalogue_inputs() {
        let policy = Deployment::select(Inputs {
            cubin_input: true,
            attestation_input: true,
            ..Default::default()
        });
        assert!(!policy.sealed && !policy.cubin && !policy.attested && !policy.qualified_default);
    }

    #[test]
    fn unified_feature_uses_cubin_and_only_an_attestation_selects_qualified_default() {
        let bare = Inputs {
            unified: true,
            ..Default::default()
        };
        assert!(!Deployment::select(bare).sealed);
        let cubin = Deployment::select(Inputs {
            cubin_input: true,
            ..bare
        });
        assert!(cubin.sealed && cubin.cubin && !cubin.attested && !cubin.qualified_default);
        let bundle = Deployment::select(Inputs {
            attestation_input: true,
            ..bare
        });
        assert!(bundle.sealed && bundle.cubin && bundle.attested && bundle.qualified_default);
    }

    #[test]
    fn legacy_flags_keep_sealed_ptx_and_attested_cubin_only_modes() {
        let ptx = Deployment::select(Inputs {
            legacy_sealed: true,
            ..Default::default()
        });
        assert!(ptx.sealed && !ptx.cubin && !ptx.attested && !ptx.qualified_default);
        let old_bundle = Deployment::select(Inputs {
            legacy_sealed: true,
            legacy_cubin: true,
            legacy_attested: true,
            ..Default::default()
        });
        assert!(old_bundle.sealed && old_bundle.cubin && old_bundle.attested);
        assert!(!old_bundle.qualified_default);
    }
}
