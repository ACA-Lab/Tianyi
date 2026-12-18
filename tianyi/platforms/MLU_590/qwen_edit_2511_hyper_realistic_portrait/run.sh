#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-imgedit-039 -m tianyi.platforms.MLU_590.qwen_edit_2511_hyper_realistic_portrait.infer "$@"
