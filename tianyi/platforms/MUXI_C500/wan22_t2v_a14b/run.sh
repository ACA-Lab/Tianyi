#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/torchao-0.15:$runtime/diffusers-0.38:$runtime/transformers-4.57:$runtime/accelerate-1.13:$runtime/lightx2v-wan22-runtime"
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_t2v_a14b.infer "$@"
