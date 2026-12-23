#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/animegamer
export TIANYI_MUXI_PYTHONPATH="/workspace:$source_dir:$source_dir/deps:/opt/tianyi/imgedit-judge"
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.animegamer.infer "$@"
