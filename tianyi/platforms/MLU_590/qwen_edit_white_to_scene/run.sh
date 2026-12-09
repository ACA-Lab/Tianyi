#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-lightning -m tianyi.platforms.MLU_590.qwen_edit_white_to_scene.infer "$@"
