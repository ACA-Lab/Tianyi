#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-causal -m tianyi.platforms.MLU_590.qwen_image_edit_causal.infer "$@"
