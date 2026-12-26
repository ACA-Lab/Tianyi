#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lynx/deps:/opt/tianyi/lynx:/opt/tianyi/insightface:/opt/tianyi/ltx23
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lynx_full.infer "$@"
