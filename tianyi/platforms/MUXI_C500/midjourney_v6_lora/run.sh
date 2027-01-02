#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sdxl-lora-legacy
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.midjourney_v6_lora.infer "$@"
