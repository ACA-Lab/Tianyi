#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2 -m tianyi.platforms.MLU_590.qwen_edit_anything2real.infer "$@"
