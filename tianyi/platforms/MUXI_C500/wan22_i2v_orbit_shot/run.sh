#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.15:/opt/tianyi/vace-preview
export TIANYI_MUXI_SHM_SIZE=8g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_i2v_orbit_shot.infer "$@"
