#!/usr/bin/env bash
# Optional reproduction of the official assistant and the Candle parity test.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cache=${1:-"$root/reference-cache"}
mkdir -p -- "$cache"
cache=$(cd "$cache" && pwd)
upstream="$cache/refmodel"
repo=https://github.com/ricuicui/pioupiou-jepa
release=v1.8.0
revision=8cd13098dd3cda2d4c9576ac67f4ff29997bb8c8
echo 'Pioupiou JEPA 1.8 — © 2026 Tony dev web. Usage non commercial.'
echo "$repo/blob/$revision/LICENSE"
if [[ ! -e "$upstream" ]]; then
    git clone --depth 1 --branch "$release" "$repo.git" "$upstream"
fi
[[ $(git -C "$upstream" rev-parse HEAD) == "$revision" ]] || { echo "Révision inattendue" >&2; exit 1; }
[[ -z $(git -C "$upstream" status --porcelain --untracked-files=no) ]] || { echo "Sources de référence modifiées" >&2; exit 1; }
(cd "$upstream" && sha256sum --quiet -c <(grep '  pioupiou-jepa/' SHA256SUMS))
unset PIOUPIOU_POIDS
export PIOUPIOU_GGUF="$cache/weights"
mkdir -p -- "$PIOUPIOU_GGUF"
get_shard() (
    set -euo pipefail
    cd "$PIOUPIOU_GGUF"
    file="pioupiou-jepa-1.8-0000$1-of-00002.gguf"
    sha="$2"
    if [[ ! -e "$file" ]]; then
        tmp=$(mktemp "$file.part.XXXXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        curl -fsSL --retry 2 "$repo/releases/download/$release/$file" -o "$tmp"
        echo "$sha  $tmp" | sha256sum -c -
        ln -- "$tmp" "$file"
    else
        echo "$sha  $file" | sha256sum -c -
    fi
)
get_shard 1 9a0fd40702e3c1fb4295fccd5a518eb06c9290f0779c09f40283638b0c1fe791
get_shard 2 519f47c2de4d8704324b409ef795aea61bd39eb9fd55664892cdc913d214b0bb
shards=("$PIOUPIOU_GGUF"/pioupiou-jepa-1.8*.gguf)
[[ ${#shards[@]} == 2 ]] || { echo "Utiliser un dossier réservé aux deux fragments officiels." >&2; exit 1; }

export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$root/target"}
if [[ ! "$cache" -ef "$root/reference-cache" ]]; then
    source "$root/scripts/stage-candle.sh"
    dir=$(mktemp -d)
    trap 'rm -rf -- "$dir"' EXIT
    stage_candle "$dir" "$root" "$(dirname "$root")" "$cache"
    root="$dir/test"
fi

runner=(cargo run --release --locked --message-format short --manifest-path "$root/scripts/Cargo.toml")
if [[ ${3:-} == --chat ]]; then
    "${runner[@]}" --bin chat
    exit 0
fi
# Build the original CLI from its pinned source with the same dependencies as parity.
runner+=(--features parity --bin pioupiou-jepa --)
"${runner[@]}" --verifier
reply=$("${runner[@]}" "${2:-Écris un courriel à M. Martin pour décaler notre rendez-vous à jeudi.}")
printf '%s\n' "$reply"
if [[ "$reply" == "(pas de réponse)" ]]; then
    echo "La commande officielle n'a proposé aucun texte. Pour dialoguer, utilisez --chat."
fi
echo "Comparaison des 600 choix entre Candle et Pioupiou"
"$root/scripts/run-parity.sh"
