#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=5
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cubecomposer:/opt/tianyi/cubecomposer/deps:/opt/tianyi/av-17.1:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/modelscope142
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cubecomposer.infer "$@"
