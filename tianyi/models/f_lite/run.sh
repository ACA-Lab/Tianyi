#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/f_lite/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-f-lite python3 -m tianyi.models.f_lite.infer "$@"
