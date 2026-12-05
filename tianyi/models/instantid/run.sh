#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-instantid \
    env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m tianyi.models.instantid.infer "$@"
