#!/usr/bin/env bash
# Pioupiou JEPA 1.8 — © 2026 Tony dev web (Ricuicui), CC BY-NC 4.0
# https://huggingface.co/Ricuicui/pioupiou-jepa-1.8
set -euo pipefail
out=${1:-jepa.bin}
sha=1e853c43858c09414e0718917169ae4569ee757bdfe1671568ed24c2eb6a7fab
repo=https://huggingface.co/Ricuicui/pioupiou-jepa-1.8/resolve/ced0ec1732b40a4190cd37da6bf476acbca99108
url=$repo/pioupiou-jepa-1.8.gguf
verify() { [[ $(sha256sum < "$1" | cut -d' ' -f1) == "$sha" ]]; }
if [[ -e "$out" ]]; then
    verify "$out" || { echo "Fichier existant différent, conservé : $out" >&2; exit 1; }
    echo "$out déjà vérifié"
    exit 0
fi
echo "Pioupiou JEPA 1.8 — © 2026 Tony dev web, CC BY-NC 4.0 (usage non commercial)"
echo 'https://creativecommons.org/licenses/by-nc/4.0/'
tmp=$(mktemp -- "$out.part.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
# Exact interval of poids/jepa.bin in the pinned single-file GGUF.
curl --fail --location --show-error --silent --retry 2 --max-filesize 19006746 \
     --range 1876217376-1895224121 "$url" -o "$tmp"
verify "$tmp" || { echo "SHA-256 de jepa.bin incorrect" >&2; exit 1; }
ln -- "$tmp" "$out"
echo "SHA-256 OK  $out"
