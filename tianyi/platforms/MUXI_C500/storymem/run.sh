#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
IFS=, read -r -a renders <<< "${MUXI_RENDER_DEVICES:-}"
if [ "${#renders[@]}" -ne 3 ]; then
    echo "Set MUXI_RENDER_DEVICES to three allocated render nodes in one MXLink group." >&2
    exit 1
fi
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/storymem:/opt/tianyi/storymem/deps:/opt/tianyi/anyflow/deps
export TIANYI_MUXI_SHM_SIZE=24g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --nnodes=1 --nproc-per-node=3 \
    --module tianyi.platforms.MUXI_C500.storymem.infer "$@"
