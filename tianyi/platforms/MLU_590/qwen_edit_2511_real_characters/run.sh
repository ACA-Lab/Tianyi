#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-2511-native -m tianyi.platforms.MLU_590.qwen_edit_2511_real_characters.infer "$@"
