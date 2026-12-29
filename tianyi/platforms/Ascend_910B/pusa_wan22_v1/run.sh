#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/pusa-wan22:/opt/sd1:/opt/wan:/opt/klein039:/opt/comfy-qwen:/opt/comfy:/opt/tianyi/flashdreams:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export VIDEOX_ATTENTION_TYPE=SDPA XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.platforms.Ascend_910B.pusa_wan22_v1.infer "$@"' bash "$@"
