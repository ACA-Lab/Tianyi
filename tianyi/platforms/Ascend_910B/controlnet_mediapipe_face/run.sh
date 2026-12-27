#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/face-mesh:/opt/sd1:/opt/sd15:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.controlnet_mediapipe_face.infer "$@"
