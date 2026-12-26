#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/fashion-tb-nodes:/opt/ComfyUI:/opt/comfy-qwen:/opt/comfy:/opt/sd1:/opt/sd15:/opt/klein
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.qwen_tryon_alpha.infer "$@"
