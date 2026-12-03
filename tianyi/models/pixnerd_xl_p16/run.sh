#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-pixnerd \
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tianyi.models.pixnerd_xl_p16.infer "$@"
