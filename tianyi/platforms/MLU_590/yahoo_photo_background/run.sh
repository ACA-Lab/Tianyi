#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_mlu590.sh"
"$runner" --yahoo-mask -m tianyi.models.yahoo_photo_background.prepare "$@"
exec "$runner" --yahoo-background -m tianyi.platforms.MLU_590.yahoo_photo_background.infer "$@"
