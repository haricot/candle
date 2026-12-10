//! Cache identities for verified CUDA catalogue images.

#[derive(Debug, Eq, PartialEq)]
pub(super) enum CudaImageKey {
    Native(candle_kernel_catalog::ArtifactKey, Option<String>),
    Typed(candle_kernel_catalog::ArtifactKey, Option<String>),
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub(super) enum CudaImageKeyRef<'a> {
    Native(&'a candle_kernel_catalog::ArtifactKey, Option<&'a str>),
    Typed(&'a candle_kernel_catalog::ArtifactKey, Option<&'a str>),
}

// Borrowed lookups avoid allocating/cloning the hash on a hot cache hit.
pub(super) trait CacheKeyIdentity {
    fn key_ref(&self) -> CudaImageKeyRef<'_>;
}
impl CacheKeyIdentity for CudaImageKey {
    fn key_ref(&self) -> CudaImageKeyRef<'_> {
        match self {
            Self::Native(key, image) => CudaImageKeyRef::Native(key, image.as_deref()),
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
            Self::Native(k, c) => CudaImageKey::Native(k.clone(), c.map(str::to_owned)),
            Self::Typed(k, c) => CudaImageKey::Typed(k.clone(), c.map(str::to_owned)),
        }
    }
}

#[cfg(test)]
#[test]
fn cuda_image_cache_keeps_format_domain_and_target_separate() {
    use candle_kernel_catalog::VerifiedArtifact;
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
            CudaImageKey::Native(key(80), None),
            CudaImageKey::Native(key(80), Some("aa".into())),
            CudaImageKey::Native(key(80), Some("bb".into())),
            CudaImageKey::Native(key(61), Some("aa".into())),
            CudaImageKey::Typed(key(80), Some("aa".into())),
        ])
        .len(),
        5
    );
    let prototype = key(80);
    let lookup = CudaImageKeyRef::Typed(&prototype, Some("aa"));
    let entries = HashMap::from([(lookup.owned(), 7)]);
    assert_eq!(entries.get(&lookup as &dyn CacheKeyIdentity), Some(&7));
    let native = CudaImageKeyRef::Native(&prototype, Some("aa"));
    assert_eq!(entries.get(&native as &dyn CacheKeyIdentity), None);
}
