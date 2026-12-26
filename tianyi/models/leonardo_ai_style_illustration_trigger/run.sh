#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a lighthouse beside a winding road' --output /outputs/leonardo_ai_style_illustration_trigger/sample.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-sdxl-watermark python -m tianyi.models.leonardo_ai_style_illustration_trigger.infer "$@"
