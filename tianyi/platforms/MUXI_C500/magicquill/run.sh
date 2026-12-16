#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
quill=/opt/tianyi/magicquill
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH="$quill:$quill/MagicQuill:$quill/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23:/opt/tianyi/comfyui"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.magicquill.infer "$@"
