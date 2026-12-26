#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/videox-fun:/opt/wan:/opt/flux:/opt/sd1:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan21_fun_v11_1_3b_control_camera.infer "$@"
