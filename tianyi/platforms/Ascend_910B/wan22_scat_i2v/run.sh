#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/wan:/opt/sd1:/opt/klein039:/opt/comfy-qwen:/opt/comfy:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan22_scat_i2v.infer "$@"
