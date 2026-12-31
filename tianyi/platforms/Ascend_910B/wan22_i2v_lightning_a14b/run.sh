#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/wan:/opt/klein:/opt/comfy-qwen:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan22_i2v_lightning_a14b.infer "$@"
