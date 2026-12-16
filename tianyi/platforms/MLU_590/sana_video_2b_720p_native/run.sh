#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sana-video-native-720p -m tianyi.platforms.MLU_590.sana_video_2b_720p_native.infer "$@"
