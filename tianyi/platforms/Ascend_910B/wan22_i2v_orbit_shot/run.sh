#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/klein:/opt/flux036:/opt/comfy-qwen:/opt/wan-i2v:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan22_i2v_orbit_shot.infer "$@"
