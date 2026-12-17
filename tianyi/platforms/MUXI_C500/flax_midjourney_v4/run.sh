#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/flax-sd:/opt/tianyi/dalle-jax/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flax_midjourney_v4.infer "$@"
