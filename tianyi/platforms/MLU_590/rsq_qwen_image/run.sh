#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-image-group-offload -m tianyi.platforms.MLU_590.rsq_qwen_image.infer "$@"
