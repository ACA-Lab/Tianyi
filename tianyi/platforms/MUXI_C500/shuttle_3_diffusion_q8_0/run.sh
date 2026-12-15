#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
# Reuse the GGUF 0.13 reader and PEFT 0.21 from the shared image.
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.38:/opt/tianyi/lightx2v
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.shuttle_3_diffusion_q8_0.infer "$@"
