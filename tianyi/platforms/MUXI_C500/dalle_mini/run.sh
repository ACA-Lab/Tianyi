#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dalle-jax:/opt/tianyi/dalle-jax/deps:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" --bash -c '
    exec env JAX_PLATFORMS=cpu USE_TORCH=0 USE_FLAX=1 \
        python3 -B -m tianyi.platforms.MUXI_C500.dalle_mini.infer "$@"
' bash "$@"
