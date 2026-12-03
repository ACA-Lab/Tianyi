#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/tianyi/stabledelight python3 -m tianyi.models.yoso_delight.infer "$@"
