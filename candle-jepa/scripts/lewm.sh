#!/usr/bin/env bash
# Decode the pinned LeRobot PushT video next to the matching controls.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v ffmpeg >/dev/null; then
    echo "FFmpeg avec décodage AV1 est nécessaire pour PushT. Les tests seuls fonctionnent avec --lewm --tests-only." >&2
    exit 1
fi
cache=target/pusht
mkdir -p "$cache"
dir=$(mktemp -d "$cache/run.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
base="https://huggingface.co/datasets/lerobot/pusht/resolve/7628202a2180972f291ba1bc6723834921e72c19"
fetch_pusht() {
    local path="$1" sha="$2" file="${1##*/}"
    local src="$cache/$file"
    if [[ ! -f "$src" ]]; then
        echo "PushT · téléchargement de $file"
        curl -fsSL --retry 2 "$base/$path" -o "$dir/$file"
        src="$dir/$file"
    fi
    if [[ $(sha256sum < "$src" | cut -d' ' -f1) != "$sha" ]]; then
        echo "Empreinte SHA-256 incorrecte pour $src" >&2
        exit 1
    fi
    if [[ "$src" == "$dir/$file" ]]; then
        ln -- "$src" "$cache/$file"
    else
        ln -- "$src" "$dir/$file"
    fi
}
fetch_pusht data/chunk-000/file-000.parquet 9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01
fetch_pusht videos/observation.image/chunk-000/file-000.mp4 f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78
ffmpeg -nostdin -v error -xerror -threads 2 -i "$dir/file-000.mp4" \
    -vf 'scale=16:16:flags=area' -pix_fmt rgb24 -f rawvideo "$dir/raw.rgb"
cargo run --release --locked --features pusht --example lewm -- "$dir"
