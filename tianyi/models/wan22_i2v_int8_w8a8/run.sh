#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan22-int8-w8a8 python -m tianyi.models.wan22_i2v_int8_w8a8.infer "$@"
