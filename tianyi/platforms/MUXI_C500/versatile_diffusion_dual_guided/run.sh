#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/diffusers-0.39
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.versatile_diffusion_dual_guided.infer "$@"
