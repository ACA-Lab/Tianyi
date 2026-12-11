#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/gguf-0.17:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/ltx23:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.scail_preview_q4_k_m.infer "$@"
