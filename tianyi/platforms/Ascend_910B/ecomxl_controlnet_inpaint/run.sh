#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
TIANYI_ASCEND_PYTHONPATH=/opt/cpu26:/opt/comfy-qwen:/opt/wan:/opt/sd15 bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.rmbg2 "$@"
export TIANYI_ASCEND_PYTHONPATH=/opt/flux:/opt/sd1:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ecomxl_controlnet_inpaint.infer "$@"
