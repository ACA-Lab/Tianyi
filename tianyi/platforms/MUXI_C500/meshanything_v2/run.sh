#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/meshanythingv2:/opt/tianyi/hunyuan3d2/geometry:/opt/tianyi/meshanything/deps:/opt/tianyi/gigatime/deps
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.meshanything_v2.infer "$@"
