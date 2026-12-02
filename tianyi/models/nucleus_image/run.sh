#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/nucleus_image/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-nucleus python3 -m tianyi.models.nucleus_image.infer "$@"
