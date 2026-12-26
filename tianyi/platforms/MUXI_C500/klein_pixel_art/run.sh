#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.37:/opt/tianyi/qwen-edit
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.klein_pixel_art.infer "$@"
