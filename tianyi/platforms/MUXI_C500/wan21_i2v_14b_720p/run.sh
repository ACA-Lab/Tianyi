#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/diffusers-0.38:$runtime/transformers-4.57:$runtime/accelerate-1.13:$runtime/lightx2v"
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_i2v_14b_720p.infer "$@"
