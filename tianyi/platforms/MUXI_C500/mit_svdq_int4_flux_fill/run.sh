#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-4.51:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mit_svdq_int4_flux_fill.infer "$@"
