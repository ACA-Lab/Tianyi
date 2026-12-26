#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/prunavaed:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.38:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.prunavaed.infer "$@"
