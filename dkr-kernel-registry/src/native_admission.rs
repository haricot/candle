//! Structural admission of an already selected native host ABI.
//! The caller's ABI adapter owns semantic rules and provenance qualification.
//! There is no CUDA architecture table or launch geometry in this layer.
use crate::VerifiedArtifact;
use std::collections::{BTreeMap, BTreeSet};

pub type NativeSymbols = Option<BTreeMap<String, String>>;

#[derive(Clone, Debug)]
pub struct Inventory {
    target_cc: u32,
    families: Vec<String>,
}

impl Inventory {
    pub fn new(target_cc: u32, families: Vec<String>) -> Result<Self, String> {
        if target_cc == 0 || families.is_empty() {
            return Err("native catalogue has no target or family inventory".into());
        }
        let mut seen = BTreeSet::new();
        for name in &families {
            if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                || !seen.insert(name.as_str())
            {
                return Err(format!("invalid or duplicate native family: {name}"));
            }
        }
        Ok(Self {
            target_cc,
            families,
        })
    }

    pub fn target_cc(&self) -> u32 {
        self.target_cc
    }

    pub fn families(&self) -> &[String] {
        &self.families
    }

    pub fn admit_device(&self, device_cc: u32) -> Result<(), String> {
        if device_cc == self.target_cc {
            Ok(())
        } else {
            Err(format!(
                "native catalogue target sm_{} does not admit device sm_{device_cc}",
                self.target_cc
            ))
        }
    }

    pub fn require_family(&self, family: &str) -> Result<(), String> {
        if self.families.iter().any(|name| name == family) {
            Ok(())
        } else {
            Err(format!("family not declared by native catalogue: {family}"))
        }
    }

    /// Check exact coverage before publishing a registry. Each row still has
    /// to pass its profile-specific ABI checks before reaching this point.
    pub fn check_rows<'a>(
        &self,
        rows: impl IntoIterator<Item = (&'a str, &'a VerifiedArtifact)>,
    ) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for (name, image) in rows {
            self.require_family(name)?;
            image.admit_exact_target(self.target_cc)?;
            if !seen.insert(name) {
                return Err(format!("duplicate native catalogue row: {name}"));
            }
        }
        if seen.len() != self.families.len() {
            return Err("incomplete native catalogue rows".into());
        }
        Ok(())
    }

    /// Verify a package's identity and bytes, without interpreting launch ABI.
    /// The caller must enforce the selected ABI profile before using the image.
    pub fn verify_image(
        &self,
        expected_family: &str,
        declared_family: &str,
        declared_target: u32,
        sha256: &str,
        ptx: String,
    ) -> Result<VerifiedArtifact, String> {
        self.require_family(expected_family)?;
        if declared_family != expected_family || declared_target != self.target_cc {
            return Err(format!(
                "native package family or target mismatch: {expected_family}"
            ));
        }
        VerifiedArtifact::new(ptx, declared_target, sha256)
    }
}

/// A generic map may not reference a function absent from the verified image.
/// The meaning, required keys and parameter widths belong to the ABI adapter.
pub fn verify_symbol_map(artifact: &VerifiedArtifact, map: &NativeSymbols) -> Result<(), String> {
    if let Some(map) = map {
        if map.values().any(|symbol| !artifact.has_entry(symbol)) {
            return Err("native entry map references an absent PTX symbol".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn exact_target_and_variable_inventory_are_data_not_architecture_policy() {
        for (cc, names) in [
            (61, vec!["unary".into()]),
            (80, vec!["elementwise".into(), "custom_gemm".into()]),
            (120, vec!["vendor_kernel".into()]),
        ] {
            let inventory = Inventory::new(cc, names).unwrap();
            let ptx = format!(".version 8.0\n.target sm_{cc}\n.address_size 64\n.visible .entry sample() {{ ret; }}\n");
            let hash = format!("{:x}", Sha256::digest(ptx.as_bytes()));
            let images = inventory
                .families()
                .iter()
                .map(|name| {
                    inventory
                        .verify_image(name, name, cc, &hash, ptx.clone())
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let rows = inventory.families().iter().map(String::as_str).zip(&images);
            inventory.admit_device(cc).unwrap();
            assert!(inventory.admit_device(cc + 1).is_err());
            inventory.check_rows(rows.clone()).unwrap();
            assert!(inventory.check_rows(rows.clone().skip(1)).is_err());
            assert!(inventory
                .check_rows(rows.clone().chain(rows.take(1)))
                .is_err());
            verify_symbol_map(
                &images[0],
                &Some(BTreeMap::from([("run".into(), "sample".into())])),
            )
            .unwrap();
            assert!(verify_symbol_map(
                &images[0],
                &Some(BTreeMap::from([("run".into(), "absent".into())]))
            )
            .is_err());
            let name = &inventory.families()[0];
            assert!(inventory
                .verify_image(name, "wrong", cc, &hash, ptx.clone())
                .is_err());
            assert!(inventory
                .verify_image(name, name, cc + 1, &hash, ptx.clone())
                .is_err());
            assert!(inventory
                .verify_image(name, name, cc, &"00".repeat(32), ptx.clone())
                .is_err());
            let wrong_header = ptx.replace(&format!("sm_{cc}"), &format!("sm_{}", cc + 1));
            let matching_hash = format!("{:x}", Sha256::digest(wrong_header.as_bytes()));
            assert!(inventory
                .verify_image(name, name, cc, &matching_hash, wrong_header)
                .is_err());
        }
    }

    #[test]
    fn rejects_empty_invalid_and_duplicate_names() {
        assert!(Inventory::new(0, vec!["unary".into()]).is_err());
        assert!(Inventory::new(80, vec![]).is_err());
        for name in ["", "../unary", "a/b", "a\\b", "a.b"] {
            assert!(Inventory::new(80, vec![name.into()]).is_err(), "{name}");
        }
        assert!(Inventory::new(80, vec!["a".into(), "a".into()]).is_err());
    }
}
