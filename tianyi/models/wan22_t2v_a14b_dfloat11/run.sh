#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-dfloat11 python -m tianyi.models.wan22_t2v_a14b_dfloat11.infer "$@"
