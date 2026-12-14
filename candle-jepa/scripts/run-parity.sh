#!/usr/bin/env bash
# Internal helper. Arguments are the two Cargo release directories and the binary weights.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
ours=$1
ref=$2
rustc --edition 2021 -O "$src/parity.rs" \
    --extern candle_jepa="$ours/libcandle_jepa.rlib" \
    --extern pioupiou_jepa="$ref/libpioupiou_jepa.rlib" \
    -L dependency="$ours/deps" -L dependency="$ref/deps" \
    -o "$ours/parity"
RAYON_NUM_THREADS=1 "$ours/parity" "$3"
