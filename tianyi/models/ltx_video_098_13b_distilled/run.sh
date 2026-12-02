#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx098 python -m tianyi.models.ltx_video_098_13b_distilled.infer "$@"
