#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/tianyi/wan21-cpu-lora
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vace-preview:/opt/tianyi/wan21-wrapper-runtime:/opt/tianyi/av-17.1:/opt/tianyi/comfyui:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.remade_cakeify.infer "$@"
