#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lightx2v env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m tianyi.models.wan22_i2v_moe_distill_lightx2v.infer "$@"
