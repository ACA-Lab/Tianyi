#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hy-motion:/opt/tianyi/hy-motion/deps:/opt/tianyi/hy-motion/infer:/opt/tianyi/transformers-5.8
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hy_motion_1_0.infer "$@"
