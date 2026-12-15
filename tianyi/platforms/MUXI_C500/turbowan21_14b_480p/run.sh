#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/turbodiffusion/src/turbodiffusion
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH="$source_dir:$source_dir/inference:/workspace/tianyi/platforms/MUXI_C500/turbowan22_a14b_i2v:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51:/opt/tianyi/turbodiffusion/deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.turbowan21_14b_480p.infer "$@"
