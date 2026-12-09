//! Runtime directory selection, separate from a catalogue's wire format.
use std::ffi::OsString;

pub(super) const CATALOG_DIR: &str = "CANDLE_CUDA_KERNEL_CATALOG_DIR";
pub(super) const LEGACY_DIR: &str = "CANDLE_DKR_S31_DIR";

pub(super) fn runtime_directory(
    configured: Option<OsString>,
    legacy: Option<OsString>,
    sealed: bool,
) -> Result<Option<OsString>, &'static str> {
    if sealed {
        if configured.is_some() {
            return Err(
                "sealed CUDA catalogue forbids CANDLE_CUDA_KERNEL_CATALOG_DIR runtime override",
            );
        }
        if legacy.is_some() {
            return Err("sealed CUDA catalogue forbids CANDLE_DKR_S31_DIR runtime override");
        }
    }
    match (configured, legacy) {
        (Some(path), Some(alias)) if path != alias => {
            Err("CANDLE_CUDA_KERNEL_CATALOG_DIR and CANDLE_DKR_S31_DIR disagree")
        }
        (path, alias) => Ok(path.or(alias)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_names_select_the_same_unsealed_directory() {
        let path = Some(OsString::from("/bundle"));
        assert_eq!(
            runtime_directory(path.clone(), None, false),
            Ok(path.clone())
        );
        assert_eq!(
            runtime_directory(None, path.clone(), false),
            Ok(path.clone())
        );
        assert_eq!(
            runtime_directory(path.clone(), path.clone(), false),
            Ok(path.clone())
        );
        assert!(runtime_directory(path, Some("/other".into()), false).is_err());
    }

    #[test]
    fn neither_name_can_redirect_a_sealed_catalogue() {
        assert_eq!(runtime_directory(None, None, true), Ok(None));
        for value in [OsString::from("/bundle"), OsString::new()] {
            assert!(runtime_directory(Some(value.clone()), None, true).is_err());
            assert!(runtime_directory(None, Some(value), true).is_err());
        }
    }
}
