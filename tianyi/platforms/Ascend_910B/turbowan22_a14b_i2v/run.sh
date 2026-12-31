#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/turbodiffusion/src/turbodiffusion:/opt/wan:/opt/comfy-qwen:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.platforms.Ascend_910B.turbowan22_a14b_i2v.infer "$@"' bash "$@"
