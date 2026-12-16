#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --modelscope-long-video -m tianyi.platforms.MLU_590.damo_text_to_video.infer "$@"
