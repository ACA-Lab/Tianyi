#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/krea2-edit/outpaint:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-5.8:/opt/tianyi/flux-dev-edit:/opt/tianyi/diffusers-0.39-stock
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.krea2_outpaint.infer "$@"
