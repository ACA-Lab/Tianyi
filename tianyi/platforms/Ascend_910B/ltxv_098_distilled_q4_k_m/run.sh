#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/ltx-distilled-gguf:/opt/ComfyUI:/opt/sd1:/opt/kleinkv:/opt/comfy-qwen:/opt/comfy:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ltxv_098_distilled_q4_k_m.infer "$@"
