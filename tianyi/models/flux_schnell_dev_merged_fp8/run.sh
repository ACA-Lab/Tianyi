#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/flux_schnell_dev_merged_fp8/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-comfy0185 python3 -m tianyi.models.flux_schnell_dev_merged_fp8.infer "$@"
