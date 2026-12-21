#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-tr456 -m tianyi.platforms.MLU_590.qwen_image_anime_irl_lora.infer "$@"
