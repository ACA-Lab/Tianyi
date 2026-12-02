#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/sd_v1_4_original/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-lightning19 python3 -m tianyi.models.sd_v1_4_original.infer "$@"
