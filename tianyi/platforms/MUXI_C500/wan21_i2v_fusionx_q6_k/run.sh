#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/cinescale/deps
export TIANYI_MUXI_OMP_NUM_THREADS=1
export TIANYI_MUXI_SHM_SIZE=12g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_i2v_fusionx_q6_k.infer "$@"
