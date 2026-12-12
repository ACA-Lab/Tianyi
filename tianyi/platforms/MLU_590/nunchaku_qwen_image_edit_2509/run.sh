#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nunchaku-qwen-edit-036 -m tianyi.platforms.MLU_590.nunchaku_qwen_image_edit_2509.infer "$@"
