#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export MCDNN_USE_DETERMINISTIC_ALGO=1
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/lcm-sdxl:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kipaki_egyptian_scifi.infer "$@"
