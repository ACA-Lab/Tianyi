#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/dvlt/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ffusion_xl_dreamshaper_lora.infer "$@"
