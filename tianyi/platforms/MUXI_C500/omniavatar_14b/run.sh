#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/omniavatar:/opt/tianyi/transformers-4.51:/opt/tianyi/humo/deps:/opt/tianyi/livetalk/deps:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run \
    --rdzv-backend=static --master-addr=127.0.0.1 --nproc-per-node=1 \
    --module tianyi.platforms.MUXI_C500.omniavatar_14b.infer "$@"
