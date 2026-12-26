#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qrcode_controlnet_sd21.infer "$@"
