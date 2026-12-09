#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/gpt-image-edit:/opt/tianyi/httpx-0.28:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.gpt_image_edit.infer "$@"
