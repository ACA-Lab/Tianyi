#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers036-tr456 python -m tianyi.models.qwen_image_anime_irl_lora.infer "$@"
