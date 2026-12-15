#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/nextstep
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nextstep_1_large_edit.infer "$@"
