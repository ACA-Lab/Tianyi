#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --candle-ltx -m tianyi.platforms.MLU_590.candle_ltx_video_098_2b.infer "$@"
