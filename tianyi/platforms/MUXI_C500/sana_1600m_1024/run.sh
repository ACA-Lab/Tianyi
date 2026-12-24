#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sana:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/imgedit-judge:/opt/tianyi/sana-deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sana_1600m_1024.infer "$@"
