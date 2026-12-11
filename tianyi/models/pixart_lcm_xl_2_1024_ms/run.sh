#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/pixart_lcm_xl_2_1024_ms/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-torch26-diffusers036 python3 -m tianyi.models.pixart_lcm_xl_2_1024_ms.infer "$@"
