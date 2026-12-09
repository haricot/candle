# Standalone Candle DKR producer

## V1 bundle assembly away from the build checkout

`dkr-cudaforge-catalog` assembles an existing set of PTX/CUBIN artifacts and
qualification metadata. It is an offline producer, not a Candle runtime
dependency and not a replacement for the traditional CUDA compiler path.
Once built, this binary can be copied to another machine or directory;
it does not read the producer checkout and needs neither a GPU nor NVCC.
Build it independently:

```sh
cargo build --manifest-path tools/dkr-s31-builder/Cargo.toml --bin dkr-cudaforge-catalog
```

With the executable on `PATH`, export or supply the qualification profile,
and point the unchanged escrowed seal at its relocated payload if needed:

```sh
dkr-cudaforge-catalog --print-profile > /handoff/sm61-profile.json
dkr-cudaforge-catalog --self-test --profile /handoff/sm61-profile.json
dkr-cudaforge-catalog \
  --profile /handoff/sm61-profile.json \
  --seal /handoff/s51-seal.json \
  --catalogue /handoff/native \
  --cubins /handoff/cubin-inventory \
  --out /handoff/new-bundle
```

The V1 profile is still **only SM61**, with the original SHA-256 identity.
Editing or reserializing the JSON is not a new qualified profile. Omitting
`--profile` uses that same built-in byte sequence, and omitting
`--catalogue` uses the location recorded in the seal, preserving existing
invocations. Relocation never rewrites the seal: its digest, index and
per-family package and CUBIN digests still have to match. The output is a
fresh directory with the same V1 manifests; Candle's consumer needs those
artifacts, not the profile or producer. This handoff is an integrity and
reproducibility check, not a signature or a hardware qualification. Use only
trusted artifact sets.

The separate `candle-dkr-s31-builder --output` PTX compiler still needs the
Candle kernel sources and appropriate CUDA compiler; `--index-existing`
reuses already staged PTX. No new architecture is enabled by moving the
bundler or its profile.

## Historical development notes

The commands below describe earlier revisions. Current builds use
[`cuda-kernel-catalog` and manifest inputs](../../candle-core/DKR-CATALOG.md);
the old Cargo aliases have been removed.

### DKR-R1.22/S3.1–S3.2 — Candle native module bridge

Branch base: d99f6d77e507688bd9e4b654fbe20ac9e18238fc. This branch is standalone and does not depend on Mistral.rs.

The eight original Candle translation units are compiled unchanged using cudaforge
0.1.6, the original legacy BF16/FP8/FP4 flags and SM61. The standalone builder is
an independent Cargo workspace; its output is not a dependency of Candle's
normal build. The new candle-core feature cuda-dkr-s31 opts into the bridge.
Set CANDLE_CUDA_KERNEL_CATALOG_DIR to the absolute output directory before creating a CUDA
device. With no variable, built-in modules are used. With the variable, all eight
manifests must pass and missing/corrupt modules are errors, not silent fallbacks.
Other Candle modules, memcpy/alloc/BLAS/cuDNN/RNG paths stay unchanged.

This is native module ABI externalization, not yet the Mistral.rs dkr.typed.v1
catalog or a prevalidated launch-plan implementation. No new fusion or numeric
algorithm is introduced. The original embedded modules still build as fallback;
removing them is deliberately deferred. The package digest verifies integrity,
not authenticity or full source provenance; only load trusted local artifacts.

## Deferred GPU qualification

Use a separate target directory for the builder and retain the normal Candle
build/cache. Do not change CUDA_COMPUTE_CAP or run cargo clean.

1. Build packages once using tools/dkr-s31-builder/Cargo.toml and --output.
2. Compile candle-core once with cuda-dkr-s31.
3. Run identical tensor tests with CANDLE_CUDA_KERNEL_CATALOG_DIR unset and set, including
   all supported dtypes, non-contiguous and offset layouts, broadcast, where,
   cast, const_set, copy2d, strided copy, empty tensors and device streams.
4. Verify module-load evidence with CANDLE_DKR_TRACE=1, parity and latency.
   A module-load event is not a per-operation launch counter.
   No performance claims or merge before the qualification.

S3.2 adds reduce.cu and indexing.cu unchanged, including Candle-NN softmax,
RMSNorm and LayerNorm through the same loader. Device construction snapshots
all eight validated PTX texts; subsequent cold loads perform no file reads.
The original feature and environment variable names remain for compatibility.
A neutral
shared runtime/typed catalog and launch plans require separate design work.

## S3.3 — GGUF and fast MMVQ

The same provider now requires ten modules, adding `quantized.cu` and `mmvq_gguf.cu`.
The latter reuses 240 existing specialized matvec entries and three Q8_1 quantizers.
The Rust path preserves batch-specific launch geometry and the resident Q8_1 scratch.
The builder and loader reject an MMVQ PTX that lacks any of the 243 expected entries.
The legacy static MMVQ path remains available with external activation unset.
Fast MMQ remains static pending a separate launch-plan port; its template symbol,
shared-memory, tile selection and stream-K launch contracts must not be replaced
with generic GEMM. No CUDA source algorithm has been changed.

## S3.3.1 — Fast MMQ

Adds the eleven original MMQ compilation units without changing CUDA source algorithms.
Each format requires 16 native C++ entries (eight widths, two boundary variants),
and the quantizer requires all three Q8_1 layouts. The builder discovers the exact
Itanium-mangled symbol names from PTX and fails if absent or ambiguous; the loader
independently reconstructs and compares this inventory, including exact PTX scalar
parameter widths. This is a compiler-ABI gate, not an
assumption that all NVCC versions will emit the same names.
SM61 uses tile_y=64, 32x8 threads, conventional tiling, exact DP4A shared bytes.
A bounded 64-entry LRU per thread retains resolved CUDA functions and geometry;
no Stream-K fixup allocation is needed in the selected external path.
Original static routes remain available when the provider is unset. S3.3.1 is
not compiled or GPU qualified yet; the previous 'MMQ pending' note above is
superseded at source level only. Total native packages: 21.


## S3.4 — Convolution, Sort and source closure

The provider covers all eleven native Candle modules, plus MMVQ and eleven
MMQ units: 23 of the 28 original CUDA translation units. Conv and Sort reuse
the existing get_or_load_func route and the unchanged kernels. The producer
and consumer check the 66 convolution/pooling/upsample/im2col symbols and
14 argsort symbols expected on SM61 with legacy BF16 enabled.

Keep cuDNN/cublas dispatch and fallbacks unchanged. The five remaining units:
- moe/moe_gguf.cu: static FFI, includes Q8_1 allocation and routed launch.
- moe/moe_simt_f16.cu: static FFI, counts and scan (Thrust prefill or light scan).
- moe/moe_wmma.cu and moe/moe_wmma_gguf.cu: omitted pre-Volta in build.rs.
- moe/moe_align.cu: built only with cuTile, not part of this SM61 profile.

Do not advertise these five as external. In particular, the pre-Volta build
omits moe_wmma_gguf.cu while candle-nn/src/moe.rs references
moe_gemm_gguf_prefill; this inherited FFI boundary needs explicit architecture
gating/link verification during the MoE closure. No stub should silently
return without producing output.

Qualification must include Conv1d/2d/transposed, im2col/col2im, padding,
dilation, non-contiguous layouts, pooling, nearest/bilinear upsample and
cuDNN fallback; argsort ascending/descending, non-power-of-two dimensions,
ties and top-k routing. F16/BF16/F32 are required where supported.
No CUDA source algorithms are changed and no static fallback has been removed.


## S3.4.1 — MoE FFI closure

The same provider now stages 25/28 CUDA units. Native MoE entry inventory:
SIMT count, prefix scan, GEMM (3); GGUF quantizer and six routed GEMMs (7).
Candle-NN opts in through cuda-dkr-s31. SIMT uses the existing light integer
scan for both prefill and decode (<=1024 experts); GGUF uses the original
DP4A route for both phases on SM61, with Candle-owned temporary workspace.
This is not a performance-qualified replacement for WMMA prefill.
Route IDs must be valid and sorted, token pair IDs a valid permutation,
as in the existing low-level API; no host readback added to inference.
The GGUF tail fix changes block barrier to warp barrier because each warp
owns separate shared memory and may return independently. Verify partial N.
Static prefill dispatch is gated by compiled capability and the Rust FFI
wrapper reports false if WMMA was not linked. No void no-op fallback.
The three excluded units remain WMMA (2) and cuTile alignment (1).
GPU, Rust compilation, ABI outputs and static link are unverified.

The GGUF package also requires the explicit warp-tail revision marker entry.
The marker is never launched; the seven required operational entries remain unchanged.

## S3.5 — Shared registry

`dkr-kernel-registry` is dependency-neutral (only SHA-256), with logical ABI
namespaces, immutable verified PTX and a generic bounded LRU. Native modules
are registered by family and target. The common `CudaDevice::get_or_load_dkr_func`
uses content-addressed module and symbol caches scoped to the existing device.
Mistral typed adapters may use the same method after their own manifest and
launch ABI validation. Legacy embedded and arbitrary custom modules remain.
No change to CUDA sources or kernel geometry in this stage.

## S5 — Runtime evidence

Set DKR_TELEMETRY=1 before first registry use. The neutral crate holds bounded
process-local counters, shared by native and typed adapters. Native submission
counts are recorded only after successful driver launch calls at instrumented
sites. Embedded and static FFI selections remain distinct. Physical module
cache events are separated from logical resolution, with artifact digest.
The counters represent host submissions, not completed kernels or CUDA Graph
replays; no synchronization is inserted. Snapshot explicitly after work has
quiesced via dkr_telemetry::snapshot_json() or EvidenceGuard; per-test nextest
processes must export separate snapshots. Disable telemetry for benchmarks.

## Convert existing V1 bundles for the generic consumer

Build the converter from this legacy tools checkout:

```sh
cargo build --manifest-path tools/dkr-s31-builder/Cargo.toml --bin dkr-s31-migrate
```

The executable is independent of the checkout at runtime. It does not need
NVCC, ptxas or a GPU. It verifies the old native module ABI/manifests, stages
a snapshot, and writes a new V2 directory. Use an existing parent directory
and a fresh output name; the tool never rewrites an input catalog or replaces
an existing output.

```sh
dkr-s31-migrate --native /handoff/old-native --out /handoff/new-catalogue
```

To also carry forward a qualified S5.5c bundle and its CUBIN-first policy:

```sh
dkr-s31-migrate \
  --native /handoff/old-native \
  --cubins /handoff/old-cubin-inventory \
  --mmq /handoff/old-bundle/mmq \
  --recipes /handoff/old-bundle/recipes \
  --attestation /handoff/old-bundle \
  --out /handoff/new-attested-catalogue
```

Indexed V1 and historical index-less V1 keep the same default launch recipes.
Supplying `--mmq` preserves S5.5a metadata; `--recipes` preserves S5.5b and
requires `--mmq`. Unattested CUBIN input preserves CUBIN-only admission.
The SHA-256, size and bytes of each PTX/CUBIN image are unchanged; only the
catalogue metadata and directory layout change. Keep the original artifacts
and receipts as provenance. Conversion is neither signing nor a substitute
for physical qualification; use only trusted source artifacts.
