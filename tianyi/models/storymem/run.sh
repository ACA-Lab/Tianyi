#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2}
exec "$root/scripts/run_a100.sh" a100-cu124-storymem python -m torch.distributed.run \
    --standalone --nproc-per-node=3 --module tianyi.models.storymem.infer "$@"
