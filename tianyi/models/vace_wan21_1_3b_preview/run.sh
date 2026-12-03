#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-vace-preview python -m tianyi.models.vace_wan21_1_3b_preview.infer "$@"
