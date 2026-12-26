#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx2v-wan22-runtime:/opt/tianyi/lightx2v:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
export TIANYI_MUXI_OMP_NUM_THREADS=6
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_lightx2v_t2v_14b.infer "$@"
