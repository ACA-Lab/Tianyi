#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-py310 \
    env PYTHONPATH=/opt/tianyi/gguf python3 -m tianyi.models.flux_schnell_dev_merged.infer "$@"
