#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/orange_mixs_aom3a1b/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ltx python3 -m tianyi.models.orange_mixs_aom3a1b.infer "$@"
