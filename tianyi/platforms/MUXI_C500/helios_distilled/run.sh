#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.37:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.13:/opt/tianyi/ltx23:/opt/tianyi/modelscope142:/opt/tianyi/transpixar/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.helios_distilled.infer "$@"
