#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-joyai-plus -m tianyi.platforms.MLU_590.joyai_image_edit_plus_comfyui.infer "$@"
