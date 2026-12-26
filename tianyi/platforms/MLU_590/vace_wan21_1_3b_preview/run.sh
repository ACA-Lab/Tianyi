#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vace-preview -m tianyi.platforms.MLU_590.vace_wan21_1_3b_preview.infer "$@"
