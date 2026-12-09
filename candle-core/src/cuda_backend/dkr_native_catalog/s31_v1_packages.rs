//! Legacy S3.1 package metadata and exact symbol ABI.
use super::contract;
use dkr_kernel_registry::native_admission::NativeSymbols;
use dkr_kernel_registry::VerifiedArtifact;
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn validate_profile(
    manifest: &Value,
    name: &str,
    image: &VerifiedArtifact,
) -> Result<NativeSymbols, String> {
    let ptx = image.ptx();
    let flags: Vec<&str> = manifest["flags"]
        .as_array()
        .map(|v| v.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if manifest["schema"].as_str() != Some(contract::SCHEMA)
        || manifest["base_revision"].as_str() != Some(contract::BASE)
        || manifest["target_cc"].as_u64() != Some(u64::from(contract::CC))
        || manifest["family"].as_str() != Some(name)
        || manifest["sha256"].as_str() != Some(image.key().sha256())
        || flags != contract::FLAGS
        || !contract::is_sm61_ptx(ptx)
        || (name == "mmvq_gguf" && !contract::has_mmvq_entries(ptx))
        || (matches!(name, "conv" | "sort") && !contract::has_conv_sort_entries(ptx, name))
        || (name.starts_with("moe_")
            && contract::moe_entries(ptx, name)
                .and_then(|entries| serde_json::to_value(entries).ok())
                .is_none_or(|entries| entries != manifest["moe_entries"]))
        || (name.starts_with("mmq_")
            && contract::mmq_entries(ptx, name)
                .and_then(|entries| serde_json::to_value(entries).ok())
                .is_none_or(|entries| entries != manifest["mmq_entries"]))
    {
        return Err(format!("Candle DKR S3.1 invalid package for {name}"));
    }
    // The legacy validator has already checked these exact maps against the PTX.
    let field = if name.starts_with("moe_") {
        Some("moe_entries")
    } else if name.starts_with("mmq_") {
        Some("mmq_entries")
    } else {
        None
    };
    let symbols = field
        .map(|key| serde_json::from_value::<BTreeMap<String, String>>(manifest[key].clone()))
        .transpose()
        .map_err(|e| format!("invalid native entry map: {e}"))?;
    Ok(symbols)
}

#[cfg(test)]
pub(in super::super::super) fn validate(
    manifest: &Value,
    name: &str,
    ptx: &str,
) -> Result<(), String> {
    super::super::NativeCatalog::legacy()
        .verify_package(manifest, name, ptx.to_owned())
        .map(|_| ())
}
