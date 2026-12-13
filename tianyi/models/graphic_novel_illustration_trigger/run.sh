#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a train crossing a mountain bridge' --output /outputs/graphic_novel_illustration_trigger/sample.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-sdxl-watermark python -m tianyi.models.graphic_novel_illustration_trigger.infer "$@"
