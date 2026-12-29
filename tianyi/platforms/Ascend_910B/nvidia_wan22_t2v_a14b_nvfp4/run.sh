#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/wan:/opt/klein039:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.nvidia_wan22_t2v_a14b_nvfp4.infer "$@"
