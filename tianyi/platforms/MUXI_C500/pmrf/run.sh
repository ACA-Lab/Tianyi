#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/workspace/tianyi/platforms/MUXI_C500/pmrf:/opt/tianyi/pmrf:/opt/tianyi/pmrf/versions:/opt/tianyi/pmrf/logger
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pmrf.infer "$@"
