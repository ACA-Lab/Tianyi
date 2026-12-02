#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/boogu_image_01_turbo/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-boogu python3 -m tianyi.models.boogu_image_01_turbo.infer "$@"
