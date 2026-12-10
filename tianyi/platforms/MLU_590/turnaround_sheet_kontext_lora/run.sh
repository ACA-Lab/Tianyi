#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --turnaround-sheet -m tianyi.platforms.MLU_590.turnaround_sheet_kontext_lora.infer "$@"
