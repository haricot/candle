//! Deployment image selection. Generic across CUDA architectures; the
//! attested catalogue itself supplies the *exact* target compute capability.
//!
//! One policy is read at CUDA-device construction. It must not be changed in
//! the middle of an inference or while a module/function cache is populated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CudaImageMode {
    /// Verified CUBIN first; PTX only after a CUDA module/function load error.
    Auto,
    /// Verified CUBIN; never fall back to PTX on driver/entrypoint errors.
    Cubin,
    /// Explicit rollback to the verified PTX from the same embedded catalogue.
    Ptx,
}

impl CudaImageMode {
    pub(super) fn parse(value: Option<&str>) -> std::result::Result<Self, &'static str> {
        match value {
            None | Some("auto") => Ok(Self::Auto),
            Some("cubin") => Ok(Self::Cubin),
            Some("ptx") => Ok(Self::Ptx),
            _ => Err("CANDLE_CUDA_KERNEL_IMAGE_MODE must be auto, cubin or ptx"),
        }
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cubin => "cubin",
            Self::Ptx => "ptx",
        }
    }

    /// Call only after both sources have been verified by the ABI adapter.
    /// The loaders include module and entrypoint admission, not execution.
    pub(super) fn load_verified<T, E>(
        self,
        cubin: Option<&[u8]>,
        load_ptx: impl FnOnce() -> Result<T, E>,
        load_cubin: impl FnOnce(&[u8]) -> Result<T, E>,
        missing_cubin: impl FnOnce() -> E,
        on_fallback: impl FnOnce(&E),
    ) -> Result<T, E> {
        match (self, cubin) {
            (Self::Ptx, _) | (Self::Auto, None) => load_ptx(),
            (Self::Cubin, Some(image)) => load_cubin(image),
            (Self::Cubin, None) => Err(missing_cubin()),
            (Self::Auto, Some(image)) => match load_cubin(image) {
                Ok(loaded) => Ok(loaded),
                Err(err) => {
                    on_fallback(&err);
                    load_ptx()
                }
            },
        }
    }

    pub(super) fn from_environment() -> crate::Result<Self> {
        // A stale strict-CUBIN setting must not silently become Auto.
        if std::env::var_os("CANDLE_DKR_IMAGE_MODE").is_some() {
            crate::bail!(
                "CANDLE_DKR_IMAGE_MODE has been replaced by CANDLE_CUDA_KERNEL_IMAGE_MODE"
            );
        }
        let setting = std::env::var_os("CANDLE_CUDA_KERNEL_IMAGE_MODE");
        let parsed = setting
            .as_deref()
            .map(|s| {
                s.to_str().ok_or_else(|| {
                    crate::Error::Msg("CANDLE_CUDA_KERNEL_IMAGE_MODE must be UTF-8".into())
                })
            })
            .transpose()?;
        Self::parse(parsed).map_err(|message| crate::Error::Msg(message.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::CudaImageMode as Mode;

    #[test]
    fn only_auto_retries_after_cubin_admission_error() {
        for (mode, binary, binary_result, expected, trace) in [
            (
                Mode::Auto,
                Some(&[1][..]),
                Ok("cubin"),
                Ok("cubin"),
                vec!["cubin"],
            ),
            (
                Mode::Auto,
                Some(&[1][..]),
                Err("admission"),
                Ok("ptx"),
                vec!["cubin", "fallback", "ptx"],
            ),
            (Mode::Auto, None, Err("admission"), Ok("ptx"), vec!["ptx"]),
            (
                Mode::Ptx,
                Some(&[1][..]),
                Err("admission"),
                Ok("ptx"),
                vec!["ptx"],
            ),
            (
                Mode::Cubin,
                Some(&[1][..]),
                Err("admission"),
                Err("admission"),
                vec!["cubin"],
            ),
            (
                Mode::Cubin,
                None,
                Ok("cubin"),
                Err("missing"),
                vec!["missing"],
            ),
        ] {
            let calls = std::cell::RefCell::new(Vec::new());
            let actual = mode.load_verified(
                binary,
                || {
                    calls.borrow_mut().push("ptx");
                    Ok("ptx")
                },
                |image| {
                    assert_eq!(image, &[1]);
                    calls.borrow_mut().push("cubin");
                    binary_result
                },
                || {
                    calls.borrow_mut().push("missing");
                    "missing"
                },
                |error| {
                    assert_eq!(*error, "admission");
                    calls.borrow_mut().push("fallback");
                },
            );
            assert_eq!(actual, expected);
            assert_eq!(calls.into_inner(), trace);
        }
    }

    #[test]
    fn qualified_default_policy_has_explicit_rollback_only() {
        assert_eq!(Mode::parse(None), Ok(Mode::Auto));
        assert_eq!(Mode::parse(Some("auto")), Ok(Mode::Auto));
        assert_eq!(Mode::parse(Some("cubin")), Ok(Mode::Cubin));
        assert_eq!(Mode::parse(Some("ptx")), Ok(Mode::Ptx));
        for value in [
            "",
            "PTX",
            "legacy",
            "filesystem",
            "disable",
            "auto ",
            "none",
        ] {
            assert!(Mode::parse(Some(value)).is_err(), "{value:?}");
        }
        assert_eq!(Mode::Auto.as_str(), "auto");
        assert_eq!(Mode::Cubin.as_str(), "cubin");
        assert_eq!(Mode::Ptx.as_str(), "ptx");
    }
}
