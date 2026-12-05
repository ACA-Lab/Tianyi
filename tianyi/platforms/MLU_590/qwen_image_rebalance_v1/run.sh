#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-qwen-rebalance -m tianyi.platforms.MLU_590.qwen_image_rebalance_v1.infer "$@"
