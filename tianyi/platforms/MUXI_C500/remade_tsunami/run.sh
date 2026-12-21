#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 2 ]; then
    echo "Set MUXI_RENDER_DEVICES to two allocated render nodes in one MXLink group." >&2
    exit 1
fi
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_SHM_SIZE=32g
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --standalone --nproc-per-node=2 --module tianyi.platforms.MUXI_C500.remade_tsunami.infer "$@"
