#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/peft-0.19:/opt/tianyi/qwen-edit
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.openfree_flux_morgenstern.infer "$@"
