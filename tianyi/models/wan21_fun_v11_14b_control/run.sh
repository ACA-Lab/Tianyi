#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan21-fun python -m tianyi.models.wan21_fun_v11_14b_control.infer "$@"
