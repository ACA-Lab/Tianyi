#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_ASSET_DIR="${TIANYI_ASSET_DIR:-$root/outputs}"
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/motif-video:/opt/tianyi/diffusers-0.40:/opt/tianyi/transformers-5.8:/opt/tianyi/peft-0.21:/opt/tianyi/gguf-0.17:/opt/tianyi/accelerate-1.13
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.motif_video_2b_q5_k_m.infer "$@"
