#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-quantstack -m tianyi.platforms.MLU_590.quantstack_qwen_image_distill_q6_k.infer "$@"
