#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/diffusers-0.38:$runtime/transformers-4.57:$runtime/wan21-wrapper-runtime:$runtime/lightx2v"
export TIANYI_MUXI_OMP_NUM_THREADS=4
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_i2v_14b_480p.infer "$@"
