#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/zeta_chroma_dino_distance/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ltx python3 -m tianyi.models.zeta_chroma_dino_distance.infer "$@"
