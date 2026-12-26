#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/pixart-caption
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nerijs_flux_dark_fantasy.infer "$@"
