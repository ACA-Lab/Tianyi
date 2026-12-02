#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-ltx python -m tianyi.models.kontext_big_head_lora.infer "$@"
