#!/usr/bin/env bash
# Keep both libraries in one Cargo graph, including toolchain, target and rustflags.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$root/target"}
export PIOUPIOU_GGUF="$root/reference-cache/weights"
unset PIOUPIOU_POIDS
export RAYON_NUM_THREADS=1
exec cargo run --release --locked --message-format short --manifest-path "$root/scripts/Cargo.toml" \
    --features parity --bin parity -- "$PIOUPIOU_GGUF/pioupiou-jepa-1.8.poids/poids/jepa.bin"
