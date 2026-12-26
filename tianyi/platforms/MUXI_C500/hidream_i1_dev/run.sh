#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 3 ]; then
    echo "Set MUXI_RENDER_DEVICES to three allocated render nodes." >&2
    exit 1
fi
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hidream_i1_dev.infer "$@"
