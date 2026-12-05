#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2,3,4}
exec "$root/scripts/run_a100.sh" a100-cu124-scail-preview python -m tianyi.models.scail_preview.infer "$@"
