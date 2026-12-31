#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/ltx097-controls/deps:/opt/ComfyUI:/opt/tianyi/comfy-ltx098/deps:/opt/sd1:/opt/kleinkv:/opt/comfy-qwen:/opt/comfy:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" --bash -c '
    export PATH=/opt/tianyi/ltx-workflow-nodes/bin:$PATH
    exec python -m tianyi.platforms.Ascend_910B.ltx097_depth_control.infer "$@"
' bash "$@"
