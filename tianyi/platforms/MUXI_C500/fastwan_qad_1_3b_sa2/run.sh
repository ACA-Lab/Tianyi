#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=1
export TIANYI_MUXI_SHM_SIZE=16g
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/fastwan-full:/opt/tianyi/fastwan-deps:/opt/tianyi/imgedit-judge:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.fastwan_qad_1_3b_sa2.infer "$@"
