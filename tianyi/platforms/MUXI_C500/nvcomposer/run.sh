#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/nvcomposer:/opt/tianyi/nvcomposer/deps:/opt/tianyi/av-17.1
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nvcomposer.infer "$@"
