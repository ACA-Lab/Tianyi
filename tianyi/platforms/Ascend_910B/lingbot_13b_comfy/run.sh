#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TORCH_COMPILE_DISABLE=1
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/lingbot-comfy:/opt/klein037:/opt/ComfyUI:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.lingbot_13b_comfy.infer "$@"
