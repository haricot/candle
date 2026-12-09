//! One native catalogue loader for build-time embedding, disk and producer checks.
//! The wire-format adapter selects a registered host ABI before generic
//! inventory and image admission. A new profile must have its own validator.
use dkr_kernel_registry::{
    native_admission::{verify_symbol_map, Inventory, NativeSymbols},
    VerifiedArtifact,
};
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

#[path = "dkr_native_catalog/s31_v1.rs"]
mod s31_v1;
#[cfg(test)]
pub(super) use s31_v1::{validate, verify_package};

/// Registered host ABI; unknown schemas cannot install arbitrary launch rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NativeRecipe {
    S31NativeV1,
}

impl NativeRecipe {
    pub(super) fn from_id(id: &str) -> Result<Self, String> {
        match id {
            s31_v1::LEGACY_RECIPE => Ok(Self::S31NativeV1),
            _ => Err(format!("unsupported native launch recipe: {id}")),
        }
    }

    pub(super) fn id(self) -> &'static str {
        match self {
            Self::S31NativeV1 => s31_v1::LEGACY_RECIPE,
        }
    }

    pub(super) fn bf16(self) -> super::abi_catalog::bf16_recipe::Bf16Recipe {
        match self {
            Self::S31NativeV1 => s31_v1::BF16,
        }
    }

    pub(super) fn fp4(self) -> super::abi_catalog::fp4_recipe::Fp4Recipe {
        match self {
            Self::S31NativeV1 => s31_v1::FP4,
        }
    }

    pub(super) fn fp8(self) -> super::abi_catalog::fp8_recipe::Fp8Recipe {
        match self {
            Self::S31NativeV1 => s31_v1::FP8,
        }
    }

    pub(super) fn routed(self) -> super::abi_catalog::routed_recipe::RoutedRecipe {
        match self {
            Self::S31NativeV1 => s31_v1::ROUTED,
        }
    }

    pub(super) fn mmq_geometry(
        self,
        codec: &str,
        rows: u32,
        batch: u32,
        padded: u32,
        warp: i32,
        limit: i32,
    ) -> Result<dkr_kernel_registry::mmq_recipe::MmqGeometry, String> {
        match self {
            Self::S31NativeV1 => s31_v1::mmq_geometry(codec, rows, batch, padded, warp, limit),
        }
    }
}

pub(super) const INDEX: &str = "native-catalog.json";
const MAX_MANIFEST: usize = 256 * 1024;

#[derive(Debug)]
pub(super) struct NativeCatalog {
    inventory: Inventory,
    pub recipe: NativeRecipe,
}

fn read_bounded(root: &Path, path: &Path, limit: usize) -> Result<String, String> {
    let resolved = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !resolved.starts_with(root) || !resolved.is_file() {
        return Err(format!("invalid native catalogue path: {}", path.display()));
    }
    let mut text = Vec::new();
    fs::File::open(&resolved)
        .map_err(|e| e.to_string())?
        .take((limit + 1) as u64)
        .read_to_end(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > limit {
        return Err(format!(
            "native catalogue file exceeds budget: {}",
            path.display()
        ));
    }
    String::from_utf8(text).map_err(|e| e.to_string())
}

impl NativeCatalog {
    pub(super) fn legacy() -> Self {
        Self {
            inventory: s31_v1::legacy_inventory(),
            recipe: NativeRecipe::S31NativeV1,
        }
    }

    pub(super) fn target_cc(&self) -> u32 {
        self.inventory.target_cc()
    }

    pub(super) fn families(&self) -> &[String] {
        self.inventory.families()
    }

    pub(super) fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    pub(super) fn index(&self) -> Value {
        match self.recipe {
            NativeRecipe::S31NativeV1 => s31_v1::index(&self.inventory),
        }
    }

    pub(super) fn parse(value: &Value) -> Result<Self, String> {
        let (inventory, recipe) = match value["schema"].as_str() {
            Some(s31_v1::SCHEMA) => s31_v1::parse(value)?,
            _ => return Err("unsupported native catalogue schema/ABI/launch recipe".into()),
        };
        Ok(Self { inventory, recipe })
    }

    /// Root must be canonical. Only an absent index enables the legacy adapter.
    pub(super) fn load(root: &Path) -> Result<Self, String> {
        let path = root.join(INDEX);
        match fs::symlink_metadata(&path) {
            Ok(_) => {
                let text = read_bounded(root, &path, MAX_MANIFEST)?;
                let value: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
                Self::parse(&value)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::legacy()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub(super) fn paths(root: &Path, family: &str) -> (PathBuf, PathBuf) {
        (
            root.join(family).join("manifest.json"),
            root.join(family).join(format!("{family}.ptx")),
        )
    }

    pub(super) fn read_package(
        &self,
        root: &Path,
        family: &str,
    ) -> Result<(VerifiedArtifact, NativeSymbols), String> {
        // Check before constructing a path from the supplied family name.
        self.inventory.require_family(family)?;
        let (manifest, artifact) = Self::paths(root, family);
        let metadata: Value = serde_json::from_str(&read_bounded(root, &manifest, MAX_MANIFEST)?)
            .map_err(|e| e.to_string())?;
        let ptx = read_bounded(root, &artifact, dkr_kernel_registry::MAX_PTX_BYTES)?;
        self.verify_package(&metadata, family, ptx)
    }

    pub(super) fn verify_package(
        &self,
        metadata: &Value,
        family: &str,
        ptx: String,
    ) -> Result<(VerifiedArtifact, NativeSymbols), String> {
        let declared_family = metadata["family"]
            .as_str()
            .ok_or("missing native package family")?;
        let declared_target = metadata["target_cc"]
            .as_u64()
            .and_then(|cc| u32::try_from(cc).ok())
            .ok_or("invalid native package target")?;
        let digest = metadata["sha256"]
            .as_str()
            .ok_or("missing native package digest")?;
        let image =
            self.inventory
                .verify_image(family, declared_family, declared_target, digest, ptx)?;
        let symbols = match self.recipe {
            NativeRecipe::S31NativeV1 => s31_v1::validate_package(metadata, family, &image)?,
        };
        verify_symbol_map(&image, &symbols)?;
        Ok((image, symbols))
    }
}
