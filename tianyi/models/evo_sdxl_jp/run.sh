#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/evo_sdxl_jp/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers037-tr456 python3 -m tianyi.models.evo_sdxl_jp.infer "$@"
