#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/lcm_dreamshaper_v7/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.lcm_dreamshaper_v7.infer "$@"
