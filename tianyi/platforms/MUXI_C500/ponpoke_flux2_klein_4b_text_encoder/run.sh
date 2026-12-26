#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/accelerate-1.15:/opt/tianyi/transformers-5.8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ponpoke_flux2_klein_4b_text_encoder.infer "$@"
