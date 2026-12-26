#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-image-realism -m tianyi.platforms.MLU_590.qwen_image_realism.infer "$@"
