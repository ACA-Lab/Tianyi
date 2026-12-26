#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/tooncomposer
export TIANYI_MUXI_PYTHONPATH="/workspace:$source_dir:$source_dir/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57"
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.tooncomposer.infer "$@"
