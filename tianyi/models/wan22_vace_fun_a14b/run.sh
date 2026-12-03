#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan22-vace python -m tianyi.models.wan22_vace_fun_a14b.infer "$@"
