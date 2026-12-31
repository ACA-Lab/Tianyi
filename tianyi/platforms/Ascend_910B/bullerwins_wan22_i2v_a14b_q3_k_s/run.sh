#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/wan:/opt/flux036:/opt/comfy-qwen
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.bullerwins_wan22_i2v_a14b_q3_k_s.infer "$@"
