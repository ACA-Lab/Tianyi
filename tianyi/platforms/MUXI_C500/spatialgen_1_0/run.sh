#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
model=/opt/tianyi/spatialgen
export TIANYI_MUXI_PYTHONPATH=/workspace:$model:$model/deps:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.spatialgen_1_0.infer "$@"
