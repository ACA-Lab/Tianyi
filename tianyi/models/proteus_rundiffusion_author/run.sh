#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/proteus_rundiffusion_author/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-sdxl-watermark python -m tianyi.models.proteus_rundiffusion_author.infer "$@"
