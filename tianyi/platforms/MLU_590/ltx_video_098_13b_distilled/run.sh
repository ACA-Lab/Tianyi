#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx098 -m tianyi.platforms.MLU_590.ltx_video_098_13b_distilled.infer "$@"
