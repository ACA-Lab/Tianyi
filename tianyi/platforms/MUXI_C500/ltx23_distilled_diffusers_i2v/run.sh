#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/ltx23:/opt/tianyi/transformers-5.8:/opt/tianyi/diffusers-0.38:/opt/tianyi/pixart-caption
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx23_distilled_diffusers_i2v.infer "$@"
