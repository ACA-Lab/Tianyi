#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --step1x-preview -m tianyi.platforms.MLU_590.step1x_edit_v1p2_preview.infer "$@"
