#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ltx-video-097 -m tianyi.platforms.MLU_590.ltx_video_097_distilled.infer "$@"
