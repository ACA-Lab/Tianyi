#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_SECOND_RENDER_DEVICE:?Set MUXI_SECOND_RENDER_DEVICE to the second allocated render node}"
export MUXI_SECOND_RENDER_DEVICE
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/cogvideox040:/opt/tianyi/transformers-4.51
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux2_klein_kv_9b_edit.infer "$@"
