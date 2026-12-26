#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-plus -m tianyi.platforms.MLU_590.qwen_edit_thisperson.infer "$@"
