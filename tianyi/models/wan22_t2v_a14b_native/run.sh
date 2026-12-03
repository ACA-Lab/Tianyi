#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2,3,4}
exec "$root/scripts/run_a100.sh" a100-cu124-wan22-a14b python -m torch.distributed.run --standalone --nproc-per-node=5 -m tianyi.models.wan22_t2v_a14b_native.infer "$@"
