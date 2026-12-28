#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy-qwen:/opt/comfy:/opt/sd1:/opt/kleinkv:/opt/klein
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vantage_qwen_image_edit_2511_gguf.infer "$@"
