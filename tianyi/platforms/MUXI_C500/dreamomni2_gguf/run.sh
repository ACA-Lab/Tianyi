#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/dreamomni2:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
    exec python3 -B -m tianyi.platforms.MUXI_C500.dreamomni2_gguf.infer "$@"
' dreamomni2_gguf "$@"
