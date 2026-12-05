#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-matrix-game \
    python -m torch.distributed.run --standalone --nproc-per-node=1 --module tianyi.models.matrix_game.infer "$@"
