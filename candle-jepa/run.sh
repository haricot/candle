#!/usr/bin/env bash
# Run the local Candle examples from any directory.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
usage() {
    echo 'Usage: ./candle-jepa/run.sh [--variants | --sadl [--tests-only] | --lewm [--tests-only] | --ijepa [image [sortie.safetensors]] | --chat | --full [demande]]'
    echo 'Sans argument, lance les tests, Pioupiou (19 Mo de poids) et les quatre exercices JEPA.'
    echo '--variants   Teste et entraîne les quatre variantes sur CPU, sans poids à télécharger.'
    echo '--sadl       Compare LeJEPA avec et sans SADL sur MNIST (11,6 Mo). --tests-only évite MNIST.'
    echo '--lewm       Compare LeWM avec et sans SADL sur PushT (7,6 Mo, FFmpeg). --tests-only évite PushT.'
    echo '--ijepa      Encode une image avec le ViT-H/14 de Meta (2,52 Go de poids).'
    echo '--chat       Ouvre Pioupiou en conversation locale (1,93 Go de poids, /quit pour quitter).'
    echo '--full       Lance le moteur Pioupiou officiel et les 600 comparaisons (1,93 Go de poids).'
}
run_variants() {
    RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}" cargo run --release --locked --example variants
}
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --sadl|--lewm)
        if (( $# > 2 )) || [[ $# == 2 && $2 != --tests-only ]]; then usage >&2; exit 2; fi
        cd "$root"
        export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}"
        name=${1#--}
        cargo test --release --locked --features sadl --test "$name"
        if (( $# == 1 )); then exec "./scripts/$name.sh"; fi
        exit 0
        ;;
    --variants)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        cd "$root"
        cargo test --release --locked --test variants
        run_variants
        exit 0
        ;;
    --ijepa)
        shift
        exec "$root/scripts/ijepa.sh" "$@"
        ;;
    --chat)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        cd "$root"
        exec ./scripts/reference.sh "$root/reference-cache" "" --chat
        ;;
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
run_variants
