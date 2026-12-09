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

### U2 WMMA dispatch and upstream qualification

On this development branch, ordinary CUDA uses driver-loaded PTX for dense
WMMA prefill and decode and for GGUF WMMA prefill. There is no runtime pilot
switch or silent fallback. The conventional producer still builds the kernel
images. The dense 16×16 prefill / 8×32 decode tiles and the GGUF 32×32 tile are
unchanged. Pre-Volta SIMT, GGUF decode and the frozen SM61 catalogue keep
their existing routes. A build targeting SM70 exposes FP16 WMMA only;
SM80+ builds additionally expose BF16.

The static WMMA launchers are reference controls, not production dispatch
alternatives in Candle NN. Keep them available for direct comparison until
physical results demonstrate bit-exact outputs, no statistically significant
P50 slowdown and at most **3%** warm P95 slowdown for every measured shape.
The threshold is an experimental tolerance. Measure cold module/entry
admission on an empty Candle cache separately (the driver JIT cache is not
controlled). Also check prefix offsets against an independent integer CPU
scan. Repeat noisy or inconclusive timings on stable clocks with the same
driver/toolkit and record the per-shape results before deleting the controls
or claiming upstream qualification.

```sh
cargo test --release -p candle-nn --features cuda --lib wmma_dense_ -- --ignored --nocapture --test-threads=1
cargo test --release -p candle-nn --features cuda --lib wmma_gguf_ -- --ignored --nocapture --test-threads=1
```

Compile and PTX ABI checks on SM70/SM80 in CI do not execute CUDA kernels.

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

### What still needs the V1 adapter

- `dkr_s31.rs` is the active native provider for existing S3.1 bundles. The
  architecture-independent checks do not replace its launch ABI.
- `dkr_s55b_build.rs` verifies and emits the optional typed recipes in sealed
  S5.5b/S5.5c bundles. Plain V1 PTX/CUBIN admission does not require these
  receipts. Ordinary CUDA and CPU builds do not run the verifier.
- `tools/dkr-s31-builder` produces or reconstitutes these artifacts; CI also
  uses it to generate V1 fixtures. It does not need to be deployed with Candle.
  The consumer can build or load existing bundles without the producer tools.

### GGUF WMMA prefill coverage

The GGUF prefill tests exercise Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.
They compare the FP32 output bits across multiple quantization blocks, a
partial output tile, and weighted and unweighted routes. A separate Q8_0 case
checks each launcher against an exactly representable CPU projection. Both timed paths
start from FP32 activations and include the cast to FP16 or BF16.
Each codec and dtype is timed at 32 and 128 tokens with the paired P50 and
3% warm P95 criteria above. Dense and GGUF are evaluated separately.
The static GGUF launcher is called directly only by the comparison tests.
The static and PTX timings compare launch paths within one revision. Keep a
baseline timing from the previous revision when assessing a shared kernel change.

To collect both sets on one idle target, run the following in the checkout
without a dispatch override. Keep the output from each machine with the
revision. The tests check the compiled PTX target against the physical device.

```sh
git rev-parse HEAD && nvcc --version && nvidia-smi --query-gpu=name,driver_version --format=csv &&
  cargo test --release -p candle-nn --features cuda --lib moe::wmma_ -- --ignored --nocapture --test-threads=1
```
