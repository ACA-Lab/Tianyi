#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/flux-text:/opt/tianyi/flux-text/deps
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux_text.infer "$@"
