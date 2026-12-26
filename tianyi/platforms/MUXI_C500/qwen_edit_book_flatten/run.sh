#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/diffusers-0.39
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_edit_book_flatten.infer "$@"
