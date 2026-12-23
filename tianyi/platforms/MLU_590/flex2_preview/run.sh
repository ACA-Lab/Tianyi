#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_mlu590.sh"
"$runner" --rmbg2-cpu -m tianyi.platforms.MLU_590.rmbg2_masks "$@"
exec "$runner" --flex2-preview -m tianyi.platforms.MLU_590.flex2_preview.infer "$@"
