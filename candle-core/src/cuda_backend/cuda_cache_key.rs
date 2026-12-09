//! Cache identities for built-in and admitted external CUDA images.

#[derive(Debug, Eq, PartialEq)]
pub(super) enum CudaImageKey {
    // IDs name immutable, compile-generated PTX in this binary.
    Builtin(usize),
    // Custom names never alias a verified artifact or built-in module.
    Custom(String),
    #[cfg(feature = "cuda-dkr-catalog")]
    Native(dkr_kernel_registry::ArtifactKey, Option<&'static str>),
    #[cfg(any(feature = "cuda-kernel-catalog", feature = "cuda-dkr-typed-image"))]
    Typed(dkr_kernel_registry::ArtifactKey, Option<String>),
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub(super) enum CudaImageKeyRef<'a> {
    Builtin(&'a usize),
    Custom(&'a str),
    #[cfg(feature = "cuda-dkr-catalog")]
    Native(&'a dkr_kernel_registry::ArtifactKey, Option<&'static str>),
    #[cfg(any(feature = "cuda-kernel-catalog", feature = "cuda-dkr-typed-image"))]
    Typed(&'a dkr_kernel_registry::ArtifactKey, Option<&'a str>),
}

// Borrowed lookups avoid allocating/cloning the hash on a hot cache hit.
pub(super) trait CacheKeyIdentity {
    fn key_ref(&self) -> CudaImageKeyRef<'_>;
}
impl CacheKeyIdentity for CudaImageKey {
    fn key_ref(&self) -> CudaImageKeyRef<'_> {
        match self {
            Self::Builtin(i) => CudaImageKeyRef::Builtin(i),
            Self::Custom(name) => CudaImageKeyRef::Custom(name),
            #[cfg(feature = "cuda-dkr-catalog")]
            Self::Native(key, image) => CudaImageKeyRef::Native(key, *image),
            #[cfg(any(feature = "cuda-kernel-catalog", feature = "cuda-dkr-typed-image"))]
            Self::Typed(key, image) => CudaImageKeyRef::Typed(key, image.as_deref()),
        }
    }
}
impl CacheKeyIdentity for CudaImageKeyRef<'_> {
    fn key_ref(&self) -> CudaImageKeyRef<'_> {
        *self
    }
}
impl std::hash::Hash for CudaImageKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.key_ref(), state)
    }
}
impl std::hash::Hash for dyn CacheKeyIdentity + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.key_ref(), state)
    }
}
impl PartialEq for dyn CacheKeyIdentity + '_ {
    fn eq(&self, rhs: &Self) -> bool {
        self.key_ref() == rhs.key_ref()
    }
}
impl Eq for dyn CacheKeyIdentity + '_ {}
impl<'a> std::borrow::Borrow<dyn CacheKeyIdentity + 'a> for CudaImageKey {
    fn borrow(&self) -> &(dyn CacheKeyIdentity + 'a) {
        self
    }
}
impl CudaImageKeyRef<'_> {
    pub(super) fn owned(self) -> CudaImageKey {
        match self {
            Self::Builtin(i) => CudaImageKey::Builtin(*i),
            Self::Custom(name) => CudaImageKey::Custom(name.to_owned()),
            #[cfg(feature = "cuda-dkr-catalog")]
            Self::Native(k, c) => CudaImageKey::Native(k.clone(), c),
            #[cfg(any(feature = "cuda-kernel-catalog", feature = "cuda-dkr-typed-image"))]
            Self::Typed(k, c) => CudaImageKey::Typed(k.clone(), c.map(str::to_owned)),
        }
    }
}

#[cfg(all(
    test,
    feature = "cuda-dkr-catalog",
    any(feature = "cuda-kernel-catalog", feature = "cuda-dkr-typed-image")
))]
#[test]
fn cuda_image_cache_keeps_format_domain_and_target_separate() {
    use dkr_kernel_registry::VerifiedArtifact;
    use std::collections::HashMap;
    let key = |cc| {
        VerifiedArtifact::from_build_verified(
            "",
            cc,
            &"ab".repeat(32),
            std::iter::empty::<String>(),
        )
        .key()
        .clone()
    };
    assert_eq!(
        std::collections::HashSet::from([
            CudaImageKey::Builtin(0),
            CudaImageKey::Native(key(80), None),
            CudaImageKey::Native(key(80), Some("aa")),
            CudaImageKey::Native(key(80), Some("bb")),
            CudaImageKey::Native(key(61), Some("aa")),
            CudaImageKey::Typed(key(80), Some("aa".into())),
        ])
        .len(),
        6
    );
    let prototype = key(80);
    let lookup = CudaImageKeyRef::Typed(&prototype, Some("aa"));
    let entries = HashMap::from([(lookup.owned(), 7)]);
    assert_eq!(entries.get(&lookup as &dyn CacheKeyIdentity), Some(&7));
    let native = CudaImageKeyRef::Native(&prototype, Some("aa"));
    assert_eq!(entries.get(&native as &dyn CacheKeyIdentity), None);
    let custom = CudaImageKeyRef::Custom("aa");
    assert_eq!(entries.get(&custom as &dyn CacheKeyIdentity), None);
}

#[cfg(test)]
#[test]
fn custom_names_lookup_by_value_and_do_not_alias_builtin_indices() {
    use std::collections::HashMap;
    let lookup = CudaImageKeyRef::Custom("0");
    let entries = HashMap::from([(lookup.owned(), 7), (CudaImageKey::Builtin(0), 9)]);
    let owned_name = "0".to_owned();
    let custom = CudaImageKeyRef::Custom(&owned_name);
    let builtin = CudaImageKeyRef::Builtin(&0);
    let absent = CudaImageKeyRef::Custom("1");
    assert_eq!(entries.get(&custom as &dyn CacheKeyIdentity), Some(&7));
    assert_eq!(entries.get(&builtin as &dyn CacheKeyIdentity), Some(&9));
    assert_eq!(entries.get(&absent as &dyn CacheKeyIdentity), None);
}
