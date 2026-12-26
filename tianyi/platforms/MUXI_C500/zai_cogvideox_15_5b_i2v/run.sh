#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cogvideox-i2v:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.13:/opt/tianyi/ltx23:/opt/tianyi/pixart-caption
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.zai_cogvideox_15_5b_i2v.infer "$@"
