#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan21-cli python -m tianyi.models.wan21_native_vace_1_3b.infer "$@"
