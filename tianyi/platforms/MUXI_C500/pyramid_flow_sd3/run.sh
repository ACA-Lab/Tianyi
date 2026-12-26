#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/pyramid-sd3:/opt/tianyi/pyramid-flow:/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" --bash -ec '
    export TORCH_COMPILE_DISABLE=1 OPENBLAS_NUM_THREADS=1
    exec python3 -B -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.infer "$@"
' bash "$@"
