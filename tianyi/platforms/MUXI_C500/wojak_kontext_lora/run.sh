#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wojak_kontext_lora.infer "$@"
