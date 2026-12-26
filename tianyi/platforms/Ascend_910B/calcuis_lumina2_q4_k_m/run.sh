#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/sd15:/opt/comfy-qwen
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.calcuis_lumina2_q4_k_m.infer "$@"
