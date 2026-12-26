#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/twinflow:/opt/tianyi/twinflow/src:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.38:/opt/tianyi/transformers-4.57:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.twinflow_qwen_image.infer "$@"
