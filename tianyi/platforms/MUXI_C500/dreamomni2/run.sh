#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dreamomni2:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/diffusers-0.38
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.dreamomni2.infer "$@"
