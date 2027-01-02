#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export MCDNN_USE_DETERMINISTIC_ALGO=1
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.haru_no_sumi.infer "$@"
