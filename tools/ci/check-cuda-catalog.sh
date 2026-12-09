#!/usr/bin/env bash
# Compile-only integration check. CUDA 12.9 is used only for the conventional
# producer. Catalogue checks neither compile its PTX fixtures nor run kernels.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 V2_FIXTURE_DIRECTORY_OR_BASE64_TGZ" >&2
    exit 2
fi
fixture=$(realpath "$1")
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bundle="$work/native"
mkdir -p "$bundle"
if [[ -d "$fixture" ]]; then
    cp -a "$fixture"/. "$bundle"
else
    base64 -d "$fixture" | tar -xz -C "$bundle"
fi
index="$bundle/native-catalog.json"
test -f "$index"

unset CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR DKR_EMBED_NATIVE_DIR DKR_EMBED_CUBIN_DIR \
    DKR_EMBED_S55_MMQ_DIR DKR_EMBED_S55B_RECIPES_DIR DKR_EMBED_S55C_CUDAFORGE_DIR
export CUDA_COMPUTE_CAP=61 CUDARC_CUDA_VERSION=12090

cargo check -p candle-nn --features cuda
cargo check -p candle-nn --features cuda-kernel-catalog

catalog_check() {
    CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR="$bundle" cargo check -p candle-nn --features cuda-kernel-catalog
}
expect_rejection() {
    local reason=$1
    if catalog_check >"$work/rejection.log" 2>&1; then
        echo "Catalogue was unexpectedly accepted: $reason" >&2
        return 1
    fi
    if ! grep -Fq "$reason" "$work/rejection.log"; then
        cat "$work/rejection.log" >&2
        return 1
    fi
    printf 'Expected refusal verified: %s\n' "$reason"
}

# These fixtures contain declarations and empty bodies: admission only.
catalog_check
mv "$index" "$work/original-index.json"
expect_rejection "No such file or directory (os error 2)"

# Neither old, unknown nor malformed metadata can select a fallback loader.
printf '%s\n' '{"schema":"CANDLE-DKR-NATIVE-CATALOG-V1","abi":"candle.native.ptx.v1"}' >"$index"
expect_rejection "unsupported CUDA catalogue schema/ABI"
printf '%s\n' '{"schema":"unrecognized"}' >"$index"
expect_rejection "unsupported CUDA catalogue schema/ABI"
printf '{' >"$index"
expect_rejection "EOF while parsing an object"

mv "$work/original-index.json" "$index"
printf '\n// changed after producing the manifest\n' >>"$bundle/unary/unary.ptx"
expect_rejection "digest mismatch"
