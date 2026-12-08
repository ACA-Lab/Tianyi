#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/av-17.1:/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:/opt/tianyi/hairfastgan/openai-clip:/opt/tianyi/modelscope142:/opt/tianyi/hairfastgan/deps:/opt/tianyi/vace-preview:/opt/tianyi/comfyui-0.37
exec "$root/scripts/run_muxic500.sh" --bash -c 'U2NET_HOME=/hf/u2net exec python3 -B "$@"' \
    python3 -m tianyi.platforms.MUXI_C500.hi3d.infer "$@"
