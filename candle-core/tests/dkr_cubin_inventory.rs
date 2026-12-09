// The same verifier used by candle-core/build.rs, runnable on CPU-only CI.
#[path = "../src/cuda_backend/dkr_catalog_build_policy.rs"]
mod catalog_build_policy;
#[path = "../src/cuda_backend/dkr_cubin_inventory.rs"]
mod cubin_inventory;
