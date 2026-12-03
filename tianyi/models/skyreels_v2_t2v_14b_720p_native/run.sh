#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-skyreels-t2v-offload python -m tianyi.models.skyreels_v2_t2v_14b_720p_native.infer "$@"
