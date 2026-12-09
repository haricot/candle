// The same verifier used by candle-core/build.rs, runnable on CPU-only CI.
#[path = "../src/cuda_backend/dkr_catalog_build_policy.rs"]
mod catalog_build_policy;
#[path = "../src/cuda_backend/dkr_cubin_inventory.rs"]
mod cubin_inventory;
#[allow(dead_code)]
#[path = "../src/cuda_backend/dkr_catalog_runtime_source.rs"]
mod runtime_source;
#[allow(dead_code)]
#[path = "../build/catalog_s31_inputs.rs"]
mod v1_inputs;
