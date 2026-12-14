#!/usr/bin/env bash
# Test a local Candle checkout without changing either working tree or Cargo.lock.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
checkout=$(cd "${1:?Indiquer la racine du dépôt Candle}" && pwd)
[[ -f "$checkout/candle-core/Cargo.toml" ]] || { echo "candle-core absent" >&2; exit 1; }
[[ -f "$checkout/candle-nn/Cargo.toml" ]] || { echo "candle-nn absent" >&2; exit 1; }
input=$(realpath -e -- "${JEPA_FILE:-$root/jepa.bin}")
export JEPA_FILE="$input"
cache=$(realpath -m -- "${2:-$root/reference-cache}")
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
mkdir "$dir/test"
cp -r "$root"/{Cargo.toml,Cargo.lock,src,tests,examples} "$dir/test/"
ln -s "$checkout" "$dir/candle"
cd "$dir/test"
sed -i -e 's@path = "../candle-core"@path = "../candle/candle-core"@' -e 's@path = "../candle-nn"@path = "../candle/candle-nn"@' Cargo.toml
export CARGO_TARGET_DIR="$root/target/compat"
tree=$(cargo tree --depth 1 --prefix none)
echo "$tree"
grep -Eq '^candle-core v[^ ]+ \(' <<< "$tree" || { echo "La version locale ne satisfait pas Cargo.toml" >&2; exit 1; }
grep -Eq '^candle-nn v[^ ]+ \(' <<< "$tree" || { echo "La version locale ne satisfait pas Cargo.toml" >&2; exit 1; }
cargo test --release --locked -- --include-ignored
ref="$cache/refmodel/pioupiou-jepa/target/release"
if [[ -f "$ref/libpioupiou_jepa.rlib" ]]; then
    cargo build --release --locked --lib
    "$root/scripts/run-parity.sh" "$CARGO_TARGET_DIR/release" "$ref" "$cache/weights/pioupiou-jepa-1.8.poids/poids/jepa.bin"
else
    echo "Les 600 comparaisons optionnelles nécessitent scripts/reference.sh"
fi
