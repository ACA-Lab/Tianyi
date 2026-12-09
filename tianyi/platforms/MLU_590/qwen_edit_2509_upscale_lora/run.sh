#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-upscale-gguf -m tianyi.platforms.MLU_590.qwen_edit_2509_upscale_lora.infer "$@"
