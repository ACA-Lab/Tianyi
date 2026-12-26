#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/ComfyUI-0.37:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/da3
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lightx2v_wan21_vae.infer "$@"
