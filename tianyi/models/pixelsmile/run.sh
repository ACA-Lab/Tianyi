#!/usr/bin/env bash
set -eu

export GPU_ID=${GPU_ID:-0,1}
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr457 \
    bash /workspace/tianyi/models/pixelsmile/runtime.sh "$@"
