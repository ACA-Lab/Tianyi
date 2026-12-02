#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/longcat_image_dev/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers040-tr581 python3 -m tianyi.models.longcat_image_dev.infer "$@"
