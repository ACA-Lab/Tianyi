#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
GPU_ID=${GPU_ID:-0,1,2,3} exec "$root/scripts/run_a100.sh" a100-cu124-wan-alpha-v1 bash -c '
    python -m tianyi.models.wan_alpha_native.infer --prepare &&
    exec python -m torch.distributed.run --standalone --nproc_per_node=4 --module tianyi.models.wan_alpha_native.infer "$@"
' bash "$@"
