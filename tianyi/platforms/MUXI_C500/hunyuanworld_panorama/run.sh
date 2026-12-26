#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/hunyuanworld-panorama:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.53
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hunyuanworld_panorama.infer "$@"
