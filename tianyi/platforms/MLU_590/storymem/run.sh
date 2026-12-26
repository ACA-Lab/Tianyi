#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --storymem -m torch.distributed.run \
    --standalone --nproc-per-node=3 --module tianyi.platforms.MLU_590.storymem.infer "$@"
