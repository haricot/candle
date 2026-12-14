#!/usr/bin/env bash
# Quick Candle smoke test, or a full comparison against Ricuicui's Rust engine.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
usage() {
    echo 'Usage: ./candle-jepa/run.sh [--full [demande]]'
    echo 'Sans argument, lance les tests et la démonstration Candle (19 Mo de poids).'
    echo 'Avec --full, lance le moteur officiel et les 600 comparaisons (1,93 Go de poids).'
}
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --full)
        if (( $# > 2 )); then usage >&2; exit 2; fi
        cd "$root"
        exec ./scripts/reference.sh "$root/reference-cache" "${2:-}"
        ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac

if [[ -n ${JEPA_FILE:-} ]]; then
    JEPA_FILE=$(realpath -e -- "$JEPA_FILE")
    export JEPA_FILE
else
    export JEPA_FILE="$root/jepa.bin"
    "$root/scripts/get-core.sh" "$JEPA_FILE"
fi
cd "$root"
cargo test --release --locked -- --include-ignored
echo "Pioupiou 1.8 · Candle CPU · Suites classées par similarité"
cargo run --release --locked -- "$JEPA_FILE" \
    "Écris un courriel à M. Martin pour décaler notre rendez-vous à jeudi." \
    "Bonjour Monsieur Martin," \
    "Seriez-vous disponible jeudi pour notre rendez-vous ?" \
    "Veuillez régler la facture de 127 euros." \
    "Il fait beau à Paris."
