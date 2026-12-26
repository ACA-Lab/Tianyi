#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --modelscope-long-video -m tianyi.platforms.MLU_590.text2video_zero_avatar.infer "$@"
