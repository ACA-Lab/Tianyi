#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --modelscope-long-video -m tianyi.platforms.MLU_590.modelscope_text_to_video_legacy.infer "$@"
