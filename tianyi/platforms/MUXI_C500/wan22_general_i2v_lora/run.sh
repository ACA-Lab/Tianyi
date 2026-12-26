#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx2v-wan22-runtime:/opt/tianyi/lightx2v:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_general_i2v_lora.infer "$@"
