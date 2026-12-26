#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-imgedit-039 -m tianyi.platforms.MLU_590.watermark_remover_kontext_lora.infer "$@"
