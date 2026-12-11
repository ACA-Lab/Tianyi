#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 2 ]; then
    echo "Set MUXI_RENDER_DEVICES to two allocated render nodes in one MXLink group." >&2
    exit 1
fi
export MUXI_RENDER_DEVICE="${renders[0]}"
export MUXI_SECOND_RENDER_DEVICE="${renders[1]}"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --rdzv-backend=static --master-addr=127.0.0.1 --nproc-per-node=2 \
    --module tianyi.platforms.MUXI_C500.remade_vintage_vhs.infer "$@"
