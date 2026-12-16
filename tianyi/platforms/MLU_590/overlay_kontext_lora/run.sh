#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kontext-tr581 -m tianyi.platforms.MLU_590.overlay_kontext_lora.infer "$@"
