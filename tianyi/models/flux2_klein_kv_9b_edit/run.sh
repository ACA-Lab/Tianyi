#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideox040 env PYTHONPATH=/opt/tianyi/diffusers040 python -m tianyi.models.flux2_klein_kv_9b_edit.infer "$@"
