//! Compatibility policy for a build that has opted into the DKR catalog.
//! This is separate from selecting or loading the CUDA image.

pub(super) const fn requires_native_catalog(
    legacy_hybrid: bool,
    qualified_native: bool,
    external_typed: bool,
) -> bool {
    !legacy_hybrid && (qualified_native || !external_typed)
}

#[cfg(test)]
mod tests {
    use super::requires_native_catalog;

    #[test]
    fn native_and_qualified_deployments_refuse_missing_catalog() {
        assert!(requires_native_catalog(false, false, false));
        assert!(requires_native_catalog(false, true, false));
        assert!(requires_native_catalog(false, true, true));
    }

    #[test]
    fn external_typed_and_legacy_hybrid_keep_compatibility() {
        assert!(!requires_native_catalog(false, false, true));
        for qualified in [false, true] {
            for typed in [false, true] {
                assert!(!requires_native_catalog(true, qualified, typed));
            }
        }
    }
}
