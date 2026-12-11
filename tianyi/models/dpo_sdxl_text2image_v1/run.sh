#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/dpo_sdxl_text2image_v1/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-torch26-diffusers036 python3 -m tianyi.models.dpo_sdxl_text2image_v1.infer "$@"
