#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.40:/opt/tianyi/pixelwave
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pixelwave_flux_dev_03.infer "$@"
