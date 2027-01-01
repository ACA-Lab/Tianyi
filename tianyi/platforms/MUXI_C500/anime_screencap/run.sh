#!/usr/bin/env bash
set -eu
export MCDNN_USE_DETERMINISTIC_ALGO=1

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR="${TIANYI_ASSET_DIR:-$root/outputs}"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.anime_screencap.infer "$@"
