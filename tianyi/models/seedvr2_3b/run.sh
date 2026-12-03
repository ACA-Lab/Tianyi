#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-seedvr2 python -m torch.distributed.run --standalone --nproc-per-node=1 -m tianyi.models.seedvr2_3b.infer "$@"
