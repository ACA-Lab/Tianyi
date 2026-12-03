#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2,3}
exec "$root/scripts/run_a100.sh" a100-cu124-wan21 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m torch.distributed.run --standalone --nproc-per-node=4 -m tianyi.models.wan21_wallace_gromit.infer "$@"
