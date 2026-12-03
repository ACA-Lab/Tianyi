#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-skyreels python -m tianyi.models.skyreels_v2_i2v_1_3b_540p_native.infer "$@"
