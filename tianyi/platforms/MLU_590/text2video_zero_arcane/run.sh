#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --text2video-zero-arcane -m tianyi.platforms.MLU_590.text2video_zero_arcane.infer "$@"
