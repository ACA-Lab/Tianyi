#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/onlyflow
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.onlyflow.infer "$@"
