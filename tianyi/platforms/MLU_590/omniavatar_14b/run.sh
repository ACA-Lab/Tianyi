#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --omniavatar -m torch.distributed.run \
    --standalone --nproc-per-node=1 --module tianyi.platforms.MLU_590.omniavatar_14b.infer "$@"
