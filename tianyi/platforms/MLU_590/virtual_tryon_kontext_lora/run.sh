#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kontext-fused-036 -m tianyi.platforms.MLU_590.virtual_tryon_kontext_lora.infer "$@"
