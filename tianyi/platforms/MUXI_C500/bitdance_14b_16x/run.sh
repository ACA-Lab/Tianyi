#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 2 ]; then
    echo "Set MUXI_RENDER_DEVICES to two allocated render nodes." >&2
    exit 1
fi
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/bitdance:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bitdance_14b_16x.infer "$@"
