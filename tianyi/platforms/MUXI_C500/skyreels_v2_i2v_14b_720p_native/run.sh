#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/skyreels-i2v-offload:/opt/tianyi/skyreels-df-usp:/opt/tianyi/accelerate-1.13:/opt/tianyi/pyramid-sd3:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/imgedit-judge
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v2_i2v_14b_720p_native.infer "$@"
