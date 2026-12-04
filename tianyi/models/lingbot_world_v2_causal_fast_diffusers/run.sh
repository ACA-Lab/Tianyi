#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2,3}
exec "$root/scripts/run_a100.sh" a100-cu124-lingbot-world-v2 env MKL_NUM_THREADS=8 \
    python -m torch.distributed.run --standalone --nproc-per-node=4 \
    --module tianyi.models.lingbot_world_v2_causal_fast_diffusers.infer "$@"
