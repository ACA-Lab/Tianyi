#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export PYTHONHASHSEED=42 TORCH_COMPILE_DISABLE=1
    exec python3 -B -m tianyi.platforms.MUXI_C500.dimensionx.infer "$@"
' dimensionx "$@"
