#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/comfyui-0.37:/opt/tianyi/ltx23:/opt/tianyi/abot-world/deps:/opt/tianyi/imgedit-judge
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_t2v_1_3b_f16_gguf.infer "$@"
