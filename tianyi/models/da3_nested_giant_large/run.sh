#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-da3 python -m tianyi.models.da3_nested_giant_large.infer "$@"
