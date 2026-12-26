#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-original -m tianyi.platforms.MLU_590.peteromallet_qwen_edit_inscene.infer "$@"
