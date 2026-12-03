#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-skyreels-i2v-offload python -m tianyi.models.skyreels_v2_i2v_14b_720p_native.infer "$@"
