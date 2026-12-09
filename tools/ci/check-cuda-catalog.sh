#!/usr/bin/env bash
# Compile-only integration check. Needs CUDA 12.9 (NVCC), Rust and a host C++
# compiler, but does not touch the driver, require a GPU or run any kernels.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bundle="$work/native"
unset DKR_EMBED_NATIVE_DIR DKR_EMBED_CUBIN_DIR DKR_EMBED_S55_MMQ_DIR \
    DKR_EMBED_S55B_RECIPES_DIR DKR_EMBED_S55C_CUDAFORGE_DIR
export CUDA_COMPUTE_CAP=61 CUDARC_CUDA_VERSION=12090

cargo check -p candle-nn --features cuda
cargo check -p candle-nn --features cuda-kernel-catalog

# The frozen legacy producer is a test-fixture generator, not part of either
# Candle build. Do not fetch any external bundle or require a special machine.
root_target="${CARGO_TARGET_DIR:-"$PWD/target"}"
CARGO_TARGET_DIR="$root_target" cargo run \
    --manifest-path tools/dkr-s31-builder/Cargo.toml \
    --bin candle-dkr-s31-builder -- --output "$bundle"

catalog_check() {
    DKR_EMBED_NATIVE_DIR="$bundle" cargo check -p candle-nn --features cuda-kernel-catalog
}
expect_rejection() {
    local reason=$1
    if catalog_check >"$work/rejection.log" 2>&1; then
        echo "Catalogue was unexpectedly accepted: $reason" >&2
        return 1
    fi
    if ! grep -F "$reason" "$work/rejection.log"; then
        cat "$work/rejection.log" >&2
        return 1
    fi
}

# Replay the same packages through V1 with and without a catalogue index.
catalog_check
mv "$bundle/native-catalog.json" "$work/original-index.json"
catalog_check

printf '%s\n' '{"schema":"unrecognized"}' >"$bundle/native-catalog.json"
expect_rejection "unsupported native catalogue schema/ABI/launch recipe"
rm "$bundle/native-catalog.json"

# A present but malformed index must not silently use the legacy fallback.
printf '{' >"$bundle/native-catalog.json"
expect_rejection "EOF while parsing an object"
mv "$work/original-index.json" "$bundle/native-catalog.json"

# The same complete inventory now contains different artifact bytes.
printf '\n// changed after producing the manifest\n' >>"$bundle/unary/unary.ptx"
expect_rejection "digest mismatch"
