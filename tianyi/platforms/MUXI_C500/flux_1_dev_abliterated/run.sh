#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.37
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux_1_dev_abliterated.infer "$@"
