#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-wan21 env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m torch.distributed.run --standalone --nproc-per-node=2 -m tianyi.models.remade_animal_documentary.infer "$@"
