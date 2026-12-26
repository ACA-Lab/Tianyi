#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux2_klein_base_4b_fp8_edit.infer "$@"
