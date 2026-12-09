#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-qwen-edit -m tianyi.platforms.MLU_590.qwen_image_edit_2509_fusion.infer "$@"
