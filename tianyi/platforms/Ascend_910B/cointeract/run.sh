#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/cointeract/source:/opt/wan:/opt/sd1:/opt/comfy-qwen:/opt/tianyi/humo:/opt/audio:/opt/tianyi/digit/deps:/opt/comfy:/opt/pixart:/opt/klein
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 VIDEOX_ATTENTION_TYPE=SDPA XFORMERS_DISABLED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.models.cointeract.infer "$@"' bash "$@"
