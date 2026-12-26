#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_mlu590.sh"
"$runner" --rmbg2-cpu -m tianyi.platforms.MLU_590.rmbg2_masks "$@"
exec "$runner" --ecomxl-inpaint -m tianyi.platforms.MLU_590.ecomxl_controlnet_inpaint.infer "$@"
