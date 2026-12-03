#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-step1x-preview python3 -m tianyi.models.step1x_edit_v1p2_preview.infer "$@"
