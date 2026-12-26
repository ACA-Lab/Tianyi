#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kontext -m tianyi.platforms.MLU_590.qwen_image_edit_2511_fp8.infer "$@"
