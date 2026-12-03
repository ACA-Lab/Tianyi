#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-candle-video python -m tianyi.models.candle_ltx_video_098_2b.infer "$@"
