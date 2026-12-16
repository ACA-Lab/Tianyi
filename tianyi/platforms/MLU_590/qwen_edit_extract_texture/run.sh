#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-039-456 -m tianyi.platforms.MLU_590.qwen_edit_extract_texture.infer "$@"
