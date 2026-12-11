#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi/kontext-tryon
export TIANYI_MUXI_PYTHONPATH="$runtime/comfyui:$runtime:$runtime/deps:/opt/tianyi/insightface:/opt/tianyi/comfyui:/opt/tianyi/humo/deps:/opt/tianyi/transformers-4.57"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kontext_tryon.infer "$@"
