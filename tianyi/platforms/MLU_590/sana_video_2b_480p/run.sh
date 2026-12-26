#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sana-video-480p -m tianyi.platforms.MLU_590.sana_video_2b_480p.infer "$@"
