#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lumipic:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lumipic_hdr.infer "$@"
