#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-nf4 -m tianyi.platforms.MLU_590.ovedrive_qwen_edit_2511_nf4.infer "$@"
