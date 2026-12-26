#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/cosmos-h-surgical
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_PYTHONPATH=/workspace:$source_dir:$source_dir/packages/cosmos-cuda:$source_dir/packages/cosmos-oss:$source_dir/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cosmos_h_surgical_simulator.infer "$@"
