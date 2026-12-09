//! The native root and generic CUBIN inventory determine the base deployment.
pub(super) fn validate_image_inputs(native: bool, cubin: bool) -> Result<(), &'static str> {
    if cubin && !native {
        return Err("companion catalogue inputs require DKR_EMBED_NATIVE_DIR");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubins_require_a_native_inventory_for_ptx_provenance() {
        assert!(validate_image_inputs(false, false).is_ok());
        assert!(validate_image_inputs(true, false).is_ok());
        assert!(validate_image_inputs(true, true).is_ok());
        assert!(validate_image_inputs(false, true).is_err());
    }
}
