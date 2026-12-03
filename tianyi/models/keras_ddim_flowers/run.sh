#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-tensorflow217 \
    env TF_FORCE_GPU_ALLOW_GROWTH=true python -m tianyi.models.keras_ddim_flowers.infer "$@"
