#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/av-17.1:/opt/tianyi/gguf-0.19:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_ti2v_5b_q6_k.infer "$@"
