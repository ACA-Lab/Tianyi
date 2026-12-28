#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/sana-video-native:/opt/tianyi/sana
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.sana_video_2b_480p_native.infer "$@"
