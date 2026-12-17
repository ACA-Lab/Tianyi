#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-036-457 -m tianyi.platforms.MLU_590.qwen_edit_anything_to_real.infer "$@"
