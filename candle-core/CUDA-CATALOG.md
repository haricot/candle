# Optional CUDA kernel catalogue

Enable `candle-core/cuda-kernel-catalog` to let Candle load precompiled CUDA
images from a V2 catalogue. This feature builds on `cuda`. In this first
integration, the CUDA toolkit still builds the standard PTX and static CUDA
archive. The catalogue supplies the runtime images for the listed families.
The normal CUDA build must support the target architecture. An SM61 catalogue
alone does not make the stock CUDA kernels compile for SM61.

| Source | Configuration |
| --- | --- |
| Filesystem | Set `CANDLE_CUDA_KERNEL_CATALOG_DIR` to an absolute path before running the program. |
| Embedded | Set `CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR` to an absolute path during the Cargo build. Embedded binaries reject runtime redirection. |

The supported families are `affine`, `binary`, `cast`, `conv`, `fill`,
`indexing`, `sort`, and `ternary`. An unlisted family, or a supported family
absent from the catalogue, uses Candle's built-in kernel. With no catalogue
configured, enabling the feature uses the regular CUDA backend. The MoE and
quantized launch paths and the custom PTX API continue to work as with `cuda`.

## Format

The root `native-catalog.json` declares schema
`CANDLE-CUDA-KERNEL-CATALOG-V2`, ABI `candle.native.ptx.v1`, the device's exact
integer `target_cc` (for example 61), `image_policy`, and a `families` object.
Each family declares the SHA-256 of `<family>/<family>.ptx` in `sha256`. For
CUBIN policies, it also declares `cubin.sha256` and `cubin.bytes` for
`<family>/<family>.cubin`. Additional metadata such as launch recipes can
travel in the same index and is available to future consumers.

Provide catalogues from a trusted producer. A digest checks whether an image
matches its index. The producer is responsible for matching the host kernel ABI
and the launch configuration. Candle rejects invalid image records and device
target mismatches. The CUDA driver resolves each entry before it can be launched.

- `ptx` loads catalogue PTX.
- `cubin-only` loads catalogue CUBIN.
- `cubin-preferred` tries CUBIN first. If the driver rejects the module or its
  first requested entry, Candle retries with that family's verified PTX.
  Once a module is in the device cache, subsequent calls use that module.

`CANDLE_CUDA_KERNEL_IMAGE_MODE=ptx` or `cubin` requests a strict representation
when permitted by the catalogue policy. This setting applies to catalogue
families. Set `CANDLE_CUDA_KERNEL_CATALOG_TRACE=1` to see which images were
loaded and whether the driver triggered a retry.
