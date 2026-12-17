#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-layered-fp8 -m tianyi.platforms.MLU_590.qwen_image_layered_fp8.infer "$@"
