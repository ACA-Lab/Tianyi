#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/consisid-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/insightface:/opt/tianyi/ecomid:/opt/tianyi/ltx23:/opt/tianyi/hairfastgan/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.consisid_preview.infer "$@"
