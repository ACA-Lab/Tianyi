#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2,3,4,5}
exec "$root/scripts/run_a100.sh" a100-cu124-yume-i2v-540p python -m tianyi.models.yume_i2v_540p.infer "$@"
