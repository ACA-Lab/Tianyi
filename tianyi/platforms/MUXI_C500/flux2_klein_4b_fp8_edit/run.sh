#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flux2_klein_4b_fp8_edit.infer "$@"
