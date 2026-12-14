#!/usr/bin/env bash
# facebook/ijepa_vith14_1k • Meta • CC BY-NC 4.0
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if (( $# > 2 )); then echo 'Usage: run.sh --ijepa [image [output.safetensors]]' >&2; exit 2; fi
if (( $# == 0 )); then
    set -- "$root/../candle-examples/examples/wuerstchen/assets/cat.jpg"
    export IJEPA_CHECK_SAMPLE=1
else
    unset IJEPA_CHECK_SAMPLE
fi
[[ -f "$1" ]] || { echo "Image introuvable : $1" >&2; exit 1; }
image=$(realpath -e -- "$1")
out=()
if (( $# == 2 )); then out=("$(realpath -m -- "$2")"); fi
weights=${IJEPA_WEIGHTS:-"$root/ijepa-vith14.safetensors"}
url=https://huggingface.co/facebook/ijepa_vith14_1k/resolve/f157467ea509bc356ff9f61fd3c0d840eec5e04e/model.safetensors
sha=ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8
verify() { [[ $(sha256sum < "$1" | cut -d' ' -f1) == "$sha" ]] || { echo "SHA-256 incorrect : $1" >&2; exit 1; }; }
if [[ -f "$weights" ]]; then
    verify "$weights"
else
    [[ -z ${IJEPA_WEIGHTS:-} ]] || { echo "Poids introuvables : $weights" >&2; exit 1; }
    echo 'Meta I-JEPA ViT-H/14 · 2,52 Go · CC BY-NC 4.0 · https://huggingface.co/facebook/ijepa_vith14_1k'
    tmp=$(mktemp -- "$weights.part.XXXXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl -fL --retry 2 --progress-bar "$url" -o "$tmp"
    verify "$tmp"
    ln -- "$tmp" "$weights"
fi
weights=$(realpath -e -- "$weights")
cd "$root"
cargo run --release --locked --features image --example ijepa -- "$weights" "$image" "${out[@]}"
