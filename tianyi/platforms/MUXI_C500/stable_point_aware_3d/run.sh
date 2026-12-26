#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
model=/opt/tianyi/stable-point-aware-3d
export TIANYI_MUXI_PYTHONPATH="$model:$model/deps:/opt/tianyi/stable-fast-3d/deps:/opt/tianyi/lbm/deps"
export PYTORCH_ENABLE_SAME_RAND_A100=1 MACA_MPS_MODE=1 PYTORCH_CONFIG_STREAM_POOLS=1,1,1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stable_point_aware_3d.infer "$@"
