#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/lightx2v:/opt/peft017:/opt/comfy-qwen:/opt/insightface:/opt/pixart:/opt/comfy:/opt/tianyi/make-it-animatable:/opt/tianyi/spatialedit
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export PLATFORM=ascend_npu VIDEOX_ATTENTION_TYPE=SDPA XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python -m tianyi.platforms.Ascend_910B.wan22_i2v_moe_distill_lightx2v.infer "$@"' bash "$@"
