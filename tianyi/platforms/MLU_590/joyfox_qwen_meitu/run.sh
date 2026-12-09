#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --joyfox-qwen-meitu -m tianyi.platforms.MLU_590.joyfox_qwen_meitu.infer "$@"
