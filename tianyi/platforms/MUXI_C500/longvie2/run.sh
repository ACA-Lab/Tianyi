#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/longvie2:$runtime/longvie2/deps:$runtime/diffusers-0.36:$runtime/accelerate-1.13:$runtime/transformers-4.51"
export TIANYI_MUXI_OMP_NUM_THREADS=8
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.longvie2.infer "$@"
