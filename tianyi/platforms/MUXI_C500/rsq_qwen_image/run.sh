#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.15:/opt/tianyi/tokenizers-0.22.1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.rsq_qwen_image.infer "$@"
