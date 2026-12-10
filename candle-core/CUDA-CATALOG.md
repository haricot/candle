# CUDA kernel catalogue

- `cuda` builds Candle's traditional built-in kernels. It does not require
  a catalogue.
- `cuda-kernel-catalog` consumes verified CUDA images without invoking the
  traditional producer or compiling its static CUDA archive.

Set `CANDLE_CUDA_KERNEL_CATALOG_DIR` to an absolute, trusted V2 directory for
filesystem loading. Alternatively, set `CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR`
during the Cargo build to make a sealed copy; a sealed binary rejects runtime
redirection. There is no implicit fallback for an absent index, an unknown ABI,
a mismatched device target or invalid image metadata.

## Optional telemetry

`cuda-kernel-telemetry` is separate from the catalogue feature and off by
default. Enable it with either producer, then set
`CANDLE_CUDA_KERNEL_TELEMETRY=1` for built-in or catalogue launch counters.
Without the feature the ordinary CUDA launch builder is used directly:
the recorder dependency and launch instrumentation are compiled out.
Counters record successful submissions through the Candle CUDA launch
builder, not CUDA execution completion. Direct C-FFI calls, raw driver
launches and CUDA graph replays are outside this scope.

## Producer/consumer contract

The mandatory `native-catalog.json` declares schema
`CANDLE-CUDA-KERNEL-CATALOG-V2`, the Candle host ABI `candle.native.ptx.v1`,
an exact `target_cc`, an `image_policy`, the complete image inventory, and
`recipes` and `mmq` launch data. Family files are
`<family>/<family>.ptx` and, when declared, `<family>/<family>.cubin`.
Each image is bound to this manifest by SHA-256; CUBIN also declares its size.
Candle validates the inventory, actual PTX entries and host ABI widths. It
does not infer launch choices from the architecture. Metadata is trusted
producer output; SHA-256 detects changes to the images and is not a signature
authenticating the producer.

- `ptx`: PTX only.
- `cubin-only`: verified CUBIN is mandatory, including at module load.
- `cubin-preferred`: both verified representations are required. The
  default is CUBIN, with retry of verified PTX only on a module or entrypoint
  admission error before launch. `CANDLE_CUDA_KERNEL_IMAGE_MODE=cubin` forbids retry;
  `CANDLE_CUDA_KERNEL_IMAGE_MODE=ptx` requests the verified PTX explicitly.
  If a launch script still sets `CANDLE_DKR_IMAGE_MODE`, replace it rather
  than unsetting it silently: Candle rejects that variable to preserve strict
  CUBIN deployments. Use `CANDLE_CUDA_KERNEL_CATALOG_TRACE=1` for admission
  diagnostics.

### Compile-only validation

```sh
CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR=/absolute/path/to/catalogue \
  cargo check -p candle-nn --features cuda-kernel-catalog
```

CI builds both modes on a CPU runner. It generates an independent,
declaration-only V2 fixture in-tree; the fixture is not a deployable
catalogue. Admission checks reject missing, old, unknown or malformed
metadata and changed image bytes. No GPU execution is implied.

### MoE dispatch

Ordinary CUDA uses the static WMMA launchers for dense MoE prefill and decode
and for GGUF MoE prefill. WMMA supports FP16 on SM70 and later targets, and
BF16 on SM80 and later targets. Pre-Volta FP16 uses SIMT, and GGUF decode
uses the conventional SIMT launcher. CI checks the static launcher linkage
for SM70 and SM80 without a GPU.

Catalogue mode dispatches MoE through the routed launch recipes in the V2
manifest. It loads the verified images without linking the static MoE archive.

### CUDA loading and caching

Traditional built-in PTX and admitted native/typed PTX or CUBIN use the same
driver-loading and per-context module/entry cache. Its keys keep built-in,
native and typed artifacts separate and include the verified target and
representation digests when applicable. Caller-supplied PTX keeps its
name-based API and a separate key namespace, but now shares the module and
entry cache. The first successful load binds the name to the module for that
device; use a different name for different PTX. The
`cuda-kernel-catalog` feature also exposes the typed transport. Transformers
and PyO3 forward the same feature.

The Rust package `candle-kernel-catalog` contains the image registry and typed launch recipes
shared by the build verifier and runtime. It does not contain a CUDA
architecture profile. The CPU build does not use this verifier.
