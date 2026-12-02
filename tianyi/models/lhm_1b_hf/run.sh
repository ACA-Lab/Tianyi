#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lhm env PYTHONHASHSEED=42 \
    python -m tianyi.models.lhm_1b_hf.infer "$@"
