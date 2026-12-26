#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:/opt/tianyi/align3r/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.align3r_depthpro.infer "$@"
