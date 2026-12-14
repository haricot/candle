#!/usr/bin/env bash
# Paired LeJEPA/SADL run. Cache verified MNIST archives only.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=target/mnist
mkdir -p "$cache"
dir=$(mktemp -d "$cache/run.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
get_idx() {
    local file="$1.gz" sha="$2"
    local src="$cache/$file"
    if [[ ! -f "$src" ]]; then
        echo "MNIST · téléchargement de $file"
        curl -fsSL --retry 2 "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "$dir/$file"
        src="$dir/$file"
    fi
    if [[ $(sha256sum < "$src" | cut -d' ' -f1) != "$sha" ]]; then
        echo "Empreinte SHA-256 incorrecte pour $src" >&2
        exit 1
    fi
    gzip -dc -- "$src" > "$dir/$1"
    if [[ ! -f "$cache/$file" ]]; then ln -- "$src" "$cache/$file"; fi
}
get_idx train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
get_idx train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
get_idx t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
get_idx t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
cargo run --release --locked --features sadl --example sadl -- "$dir"
