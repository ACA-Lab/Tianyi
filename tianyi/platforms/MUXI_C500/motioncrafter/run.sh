#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/motioncrafter:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/pillow-12.3:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.motioncrafter.infer "$@"
