#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/imgedit-judge:/opt/tianyi/httpx-0.28
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.quantfunc_nunchaku_qwen_image_edit_2511.infer "$@"
