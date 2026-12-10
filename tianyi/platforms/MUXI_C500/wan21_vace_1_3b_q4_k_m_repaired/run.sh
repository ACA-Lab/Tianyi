#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-v0.37.0
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/cinescale/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_vace_1_3b_q4_k_m_repaired.infer "$@"
