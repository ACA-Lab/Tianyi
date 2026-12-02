#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/waifu_diffusion_v1_3/bench.png
fi
export GPU_ID=${GPU_ID:-0,1,2}
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.waifu_diffusion_v1_3.infer "$@"
