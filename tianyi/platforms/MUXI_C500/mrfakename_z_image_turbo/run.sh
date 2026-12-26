#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.40:/opt/tianyi/diffusers-0.40-deps:/opt/tianyi/transformers-5.8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mrfakename_z_image_turbo.infer "$@"
