#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dalle-jax/deps:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" --bash -c '
    exec env JAX_PLATFORMS=cpu python3 -B -m tianyi.platforms.MUXI_C500.flax_dalle_mini.infer "$@"
' bash "$@"
