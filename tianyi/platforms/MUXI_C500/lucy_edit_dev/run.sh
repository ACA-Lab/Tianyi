#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lucy_edit_dev.infer "$@"
