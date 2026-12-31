#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/lingbot-world-v2-comfy:/opt/ComfyUI:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.platforms.Ascend_910B.lingbot_world_v2_comfy.infer "$@"' bash "$@"
