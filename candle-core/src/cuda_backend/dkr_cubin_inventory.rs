//! Build-side verification of the CUBIN companion inventory. The verified
//! native catalogue, not the CUBIN producer, determines target and coverage.
use serde_json::Value;

pub(super) fn validate_inventory(
    manifest: &Value,
    target_cc: u32,
    families: &[String],
) -> Result<(), String> {
    let rows = manifest["families"]
        .as_object()
        .ok_or("missing CUBIN family inventory")?;
    let version = manifest["ptxas_version"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing CUBIN toolchain provenance")?;
    if manifest["schema"].as_str() != Some("CANDLE-DKR-R124-S54B-CUBIN-V1")
        || manifest["target_cc"].as_u64() != Some(u64::from(target_cc))
        || rows.len() != families.len()
    {
        return Err("CUBIN manifest schema, target or inventory mismatch".into());
    }
    for family in families {
        let row = rows
            .get(family)
            .ok_or_else(|| format!("missing CUBIN family: {family}"))?;
        if row["target_cc"].as_u64() != Some(u64::from(target_cc))
            || row["ptxas_version"].as_str() != Some(version)
        {
            return Err(format!(
                "CUBIN {family} target/toolchain provenance mismatch"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(cc: u32, toolchain: &str) -> Value {
        json!({
            "schema": "CANDLE-DKR-R124-S54B-CUBIN-V1",
            "target_cc": cc,
            "ptxas_version": toolchain,
            "families": {
                "unary": {"target_cc": cc, "ptxas_version": toolchain},
                "binary": {"target_cc": cc, "ptxas_version": toolchain}
            }
        })
    }

    #[test]
    fn coverage_and_toolchain_come_from_qualified_metadata() {
        let families = ["unary".into(), "binary".into()];
        for (cc, toolchain) in [(61, "release 12.9"), (80, "release 13.0")] {
            assert!(validate_inventory(&fixture(cc, toolchain), cc, &families).is_ok());
        }
    }

    #[test]
    fn rejects_mixed_metadata_and_inventory_substitution() {
        let families = ["unary".into(), "binary".into()];
        let original = fixture(80, "release 13.0");
        assert!(validate_inventory(&original, 61, &families).is_err());
        assert!(validate_inventory(&original, 80, &["unary".into(), "cast".into()]).is_err());
        assert!(validate_inventory(&fixture(80, " "), 80, &families).is_err());
        let mut mixed = original.clone();
        mixed["families"]["unary"]["target_cc"] = json!(61);
        assert!(validate_inventory(&mixed, 80, &families).is_err());
        mixed = original;
        mixed["families"]["unary"]["ptxas_version"] = json!("release 12.9");
        assert!(validate_inventory(&mixed, 80, &families).is_err());
    }
}
