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
  diagnostics and `CANDLE_CUDA_KERNEL_TELEMETRY=1` for kernel counters.

### Migrating a V1 deployment

Run [the offline V1 converter](https://github.com/haricot/candle/tree/7e32714555bfa56414bb66ad2b90ea8728dcd02f/tools/dkr-s31-builder#convert-existing-v1-bundles-for-the-generic-consumer)
from the separate tooling branch into a fresh output directory. It verifies
the old index or the original indexless packages and the supplied CUBIN and
companion receipts. It copies image bytes unchanged and writes the new
metadata, including the original launch policy. It never runs NVCC or ptxas.
Candle does not read the V1 format, `CANDLE_DKR_S31_DIR` or the separate
`DKR_EMBED_*` paths. Point Candle only at the converted directory:

```sh
CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR=/absolute/path/to/converted \
  cargo check -p candle-nn --features cuda-kernel-catalog
```

The CI builds both modes on a CPU runner and feeds a pinned host-only V2
fixture to the catalogue path. Its PTX bodies are empty; it is not deployable.
The workflow checks that missing, old, unknown or malformed metadata and
changed image bytes are rejected. No hardware qualification is implied.

### WMMA dispatch and qualification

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

The SM61 archive-specific timings, PTX/CUBIN captures, and full GLM
checkpoint experiment are kept at the
[qualification checkpoint](https://github.com/haricot/candle/tree/17ea218da30d1df019a1d21557f35e7d215d34b6)
rather than carried by the consumer branch. Catalogue launch and integrity
tests remain in Candle.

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
