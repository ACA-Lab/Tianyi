#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/accelerate-1.13:/opt/tianyi/qwen-edit
exec "$root/scripts/run_muxic500.sh" --bash -ec '
    export OPENBLAS_NUM_THREADS=4
    exec python3 -B -m tianyi.platforms.MUXI_C500.klein_virtual_tryon.infer "$@"
' bash "$@"
