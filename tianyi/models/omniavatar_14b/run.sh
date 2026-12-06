#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-omniavatar \
    python -m torch.distributed.run --standalone --nproc-per-node=1 \
    --module tianyi.models.omniavatar_14b.infer "$@"
