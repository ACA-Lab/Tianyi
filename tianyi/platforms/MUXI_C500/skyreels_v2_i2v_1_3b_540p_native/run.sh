#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/skyreels:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/imgedit-judge
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v2_i2v_1_3b_540p_native.infer "$@"
