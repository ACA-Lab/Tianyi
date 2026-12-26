#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-kontext -m tianyi.platforms.MLU_590.kontext_big_head_lora.infer "$@"
