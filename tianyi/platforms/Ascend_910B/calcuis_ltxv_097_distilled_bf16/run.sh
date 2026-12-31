#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/sd1:/opt/kleinkv:/opt/comfy-qwen:/opt/comfy:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.calcuis_ltxv_097_distilled_bf16.infer "$@"
