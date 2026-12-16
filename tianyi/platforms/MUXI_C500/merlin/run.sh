#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/merlin:/opt/tianyi/merlin/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/voxtell
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.merlin.infer "$@"
