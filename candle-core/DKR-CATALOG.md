# CUDA kernel catalogue (migration)

- Use `cuda` for Candle's traditional built-in kernels. It does not need a
  catalogue or an input bundle.
- Use `cuda-kernel-catalog` for verified native and typed images. This is the
  only catalogue feature; use it on the consuming Candle crate. Catalogue
  builds contain neither built-in PTX nor the traditional static CUDA archive.
- Without embedded input, set `CANDLE_CUDA_KERNEL_CATALOG_DIR` to an absolute
  path to the trusted native catalogue at runtime. The historical
  `CANDLE_DKR_S31_DIR` is an alias; if both are set, use the same path in both.
  A missing, incomplete or incompatible catalogue is an error, not a request
  for built-in kernels.
- To seal a catalogue at build time, set `DKR_EMBED_NATIVE_DIR`. Optional
  `DKR_EMBED_CUBIN_DIR` adds verified CUBIN images. Sealed builds reject both
  runtime directory variables, even when they point to the original directory.
  The S5.5 MMQ, recipes and attestation inputs below are specific to the V1
  adapter, not requirements for generic image admission.

**Migration from old feature names:** remove `cuda-dkr-*` and
`cuda-legacy-*` from consumers. Select either traditional `cuda` or
`cuda-kernel-catalog` plus the matching input bundle. The old hybrid and
typed-only feature combinations are not modes of this branch. The software
BF16, FP8 and NVFP4 variants remain available in the qualified SM61 catalogue;
the ordinary CUDA producer no longer accepts feature switches for them.

### Admission and legacy compatibility

The common admission layer checks a declared exact target, a complete
inventory of unique families, verified image bytes, and that symbol-map
references exist in the PTX. It has no list of supported GPU architectures,
kernel families, or launch geometries. Build-time embedding and runtime
loading use the same inventory and identity rules. The CUBIN companion must
cover the verified PTX inventory with matching target and per-image provenance;
the assembler version is provenance, not a hard-coded CUDA version.

The S3.1 adapter still owns the historical SM61 launch ABI: target, family
set, source and flags, symbol rules, and the S5.5 companion receipt checks.
The same indexed and older index-less bundles are accepted without a format
or manifest rewrite. An absent index selects S3.1 for compatibility; an
invalid or unknown index does not fall back. The structural tests can admit
synthetic inventories for other targets, but a new real native catalogue
still requires its own registered ABI adapter and qualification. Do not
relabel a V1 SM61 bundle to make it load on a different architecture.

The producer can run separately: Candle reads its artifacts and receipt files
without invoking a producer or reading its source and qualification tools.
The GPU-free CI checks CPU, classic CUDA compilation, filesystem catalogue
compilation, both variants of a sealed V1 bundle, and rejection of an unknown
or malformed index and a modified PTX artifact. The compilation job requires
CUDA 12.9 but never runs a kernel; reproduce it with
`bash tools/ci/check-cuda-catalog.sh`. The host policy checks can run without
the toolkit: `cargo test -p candle-core --test dkr_cubin_inventory`.

For an existing, qualified S5.5c bundle, keep the artifacts unchanged and
point all paths to that same bundle's data:

```sh
DKR_EMBED_NATIVE_DIR=/absolute/path/to/native \
DKR_EMBED_CUBIN_DIR=/absolute/path/to/cubins-inventory \
DKR_EMBED_S55_MMQ_DIR=/absolute/path/to/bundle/mmq \
DKR_EMBED_S55B_RECIPES_DIR=/absolute/path/to/bundle/recipes \
DKR_EMBED_S55C_CUDAFORGE_DIR=/absolute/path/to/bundle \
cargo check -p candle-nn --features cuda-kernel-catalog
```

This checks admission and the Rust build, not kernel execution. The native
bundle does not cover cuTile routing alignment or traditional WMMA launchers.
The traditional cuTile build now loads its two routing-alignment kernels as
PTX through Candle's driver cache instead of linking a host launcher. The
frozen SM61 bundle is unchanged; use traditional CUDA for cuTile.

For the cuTile alignment change, the direct driver launch retains both original
kernel launch geometries and the original scatter order guarantees. Check the
generated entry ABI with:

```sh
cargo test --manifest-path candle-kernels/Cargo.toml --features cutile moe_alignment_ptx_entry_parameter_widths
```

On a CUDA GPU supported by the selected toolkit, the dedicated regression
test also checks offset views, inactive routes, expert bins and padding:

```sh
cargo test -p candle-nn --features cutile --lib alignment_ptx_routes_offset_views_and_preserves_padding -- --ignored
```

### U2 dense WMMA cutover

One temporary control applies to both dense phases:
`CANDLE_MOE_DENSE_WMMA=ptx` opts into driver-loaded dense prefill and decode.
It replaces the earlier decode-only switch. The dense kernels retain their
16×16 prefill / 8×32 decode tiles. The driver path uses the light integer scan
for up to 1,024 experts and hierarchical tiled offsets for larger prefill
inventories. GGUF, Pascal/SIMT and the frozen SM61 catalogue do not use this
switch. The conventional dense launcher remains the test control, not a second
supported destination for U2.

**Promotion gate.** With the pilot switch unset, run the tests below on SM70
(FP16) and SM80+ (FP16 and BF16), using a build for the respective architecture.
Compare the dense output bits against the static launcher and a CPU reference
with exactly representable inputs, signed dot products and a single final
FP16/BF16 rounding. Check the GPU prefix offsets against an integer CPU scan.
On an idle device, measure first module/entry admission with an empty Candle
cache separately (the driver JIT cache is not controlled by this test). For
warm launches in both phases, there must be no statistically detectable P50
slowdown (paired sign test, corrected for the number of cases), and the
per-shape PTX/legacy P95 ratio must be **≤1.03**. This 3% margin is an
experimental tolerance, not a performance target or proof of equivalence.
Repeat noisy or inconclusive timings on stable clocks; the cached path should
perform at least as well as the reference. Keep the GPU/toolkit, build
revision and per-shape results with the promotion commit.

```sh
cargo test --release -p candle-nn --features cuda --lib wmma_dense_ -- --ignored --nocapture --test-threads=1
```

**When the gate passes:** switch dense WMMA to the driver path and remove
`CANDLE_MOE_DENSE_WMMA`, the static dense `moe_gemm_wmma` call/export and
its Rust compatibility shim in the **same change**. Preserve the independent
SIMT fallback for Pascal. If the gate fails, fix the regression before
promotion; do not make silent fallback part of the driver path. GGUF WMMA
prefill is a separate migration and must not keep the dense switch alive.

### Consolidated loading and feature entry point

Traditional built-in PTX and admitted native/typed PTX or CUBIN use the same
driver-loading and per-context module/entry cache. Its keys keep built-in,
native and typed artifacts separate and include the verified target and
representation digests when applicable. Caller-supplied PTX keeps its
name-based API and a separate key namespace, but now shares the module and
entry cache. The first successful load binds the name to the module for that
device; use a different name for different PTX. The
`cuda-kernel-catalog` feature also exposes the typed transport. Transformers
and PyO3 forward the same feature.

The Rust package `candle-kernel-catalog` holds the host-side S3.1 ABI and
launch recipes shared by the producer, build verifier and runtime. It has
no dependencies. The CPU build of `candle-core` omits this package and
the catalogue verifier. The `cuda-kernel-catalog` feature remains the
application entry point.

The SM61 production profile is still frozen. Its standalone bundler can
verify and repackage a relocated sealed inventory using the exported
profile; see the [builder documentation](../tools/dkr-s31-builder/README.md).
Relocation does not requalify it for another architecture.

### GGUF WMMA prefill candidate

The GGUF prefill tests exercise Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.
They compare the FP32 output bits across multiple quantization blocks, a
partial output tile, and weighted and unweighted routes. A separate Q8_0 case
checks each launcher against an exactly representable CPU projection. Both timed paths
start from FP32 activations and include the cast to FP16 or BF16.
Each codec and dtype is timed at 32 and 128 tokens with the paired P50 and
3% warm P95 criteria above. Dense and GGUF are evaluated separately.
The static GGUF launcher remains the production reference pending GPU results.
The static and PTX timings compare launch paths within one revision. Keep a
baseline timing from the previous revision when assessing a shared kernel change.

```sh
cargo test --release -p candle-nn --features cuda --lib wmma_gguf_prefill_ -- --ignored --nocapture --test-threads=1
```

To collect both sets on one idle target, run the following in the checkout
with `CANDLE_MOE_DENSE_WMMA` unset. Keep the output from each machine with the
revision. The tests check the compiled PTX target against the physical device.

```sh
git rev-parse HEAD && nvcc --version && nvidia-smi --query-gpu=name,driver_version --format=csv &&
  cargo test --release -p candle-nn --features cuda --lib moe::wmma_ -- --ignored --nocapture --test-threads=1
```
