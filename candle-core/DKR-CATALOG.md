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
bundle does not cover cuTile's alignment FFI or traditional WMMA launchers.
The legacy BF16/FP8/FP4 feature names still select their historical kernels in
hybrid builds; they are not needed by the sealed catalogue consumer.
