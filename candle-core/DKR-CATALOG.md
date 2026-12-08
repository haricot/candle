# CUDA kernel catalogue (migration)

- `cuda` retains Candle's traditional CUDA kernel producer.
- `cuda-kernel-catalog` selects the catalogue consumer, including on
  `candle-nn`. The historical `cuda-dkr-catalog` name remains compatible.
  The consumer does not compile Candle's built-in PTX or static FFI unless
  a legacy hybrid feature is explicitly enabled.
- Set `DKR_EMBED_NATIVE_DIR` to an absolute path to the qualified native
  catalogue before building. To embed verified MMQ geometry, set
  `DKR_EMBED_S55_MMQ_DIR`. To embed the companion FP8, FP4, BF16 and
  routed launch recipes, set `DKR_EMBED_S55B_RECIPES_DIR` as well. These
  two capabilities do not require their legacy Cargo feature switches.
  Embedded recipes never apply to a filesystem provider selected at runtime.
- With `cuda-kernel-catalog`, `DKR_EMBED_CUBIN_DIR` opts into sealed CUBIN
  deployment. Also supplying `DKR_EMBED_S55C_CUDAFORGE_DIR` requires all
  companion manifests and selects the qualified CUBIN-first image policy;
  an incomplete or inconsistent bundle fails the build. The existing
  strict aliases preserve their original behavior. A sealed binary does
  not accept a replacement filesystem catalogue or fall back to built-in
  PTX.

The CUBIN companion must cover exactly the verified PTX inventory, with the
same target, PTX digest and per-image provenance. Its toolkit release string
is provenance, not a hard-coded CUDA version requirement. The original
S3.1/S5.5c catalogue and ABI profile are still validated as a historical
SM61 contract. Generalizing the CUBIN inventory validator is not qualification
of a second GPU architecture.

Hardware-independent check: `cargo test -p candle-core --test dkr_cubin_inventory`.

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
frozen SM61 bundle is unchanged; catalogue builds still cannot opt into
cuTile unless using the existing non-sealed hybrid build.

The legacy BF16/FP8/FP4 feature names still select their historical kernels in
hybrid builds; they are not needed by the sealed catalogue consumer.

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
The dense outputs and GPU prefix offsets must match their oracles exactly.
On an idle device, check the per-shape PTX/legacy p95 ratio (budget: **≤1.10**)
for both phases. Repeat the timing on stable clocks if it is noisy. Keep the
GPU/toolkit, build revision and per-shape results with the promotion commit.

```sh
cargo test -p candle-nn --features cuda --lib wmma_dense_ -- --ignored --nocapture --test-threads=1
```

**When the gate passes:** switch dense WMMA to the driver path and remove
`CANDLE_MOE_DENSE_WMMA`, the static dense `moe_gemm_wmma` call/export and its
Pascal compatibility stub in the **same change**. Preserve the independent
SIMT fallback for Pascal. If the gate fails, fix the regression before
promotion; do not make silent fallback part of the driver path. GGUF WMMA
prefill is a separate migration and must not keep the dense switch alive.
