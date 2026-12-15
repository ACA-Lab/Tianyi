#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx env PYTHONPATH=/workspace:/opt/ComfyUI \
    python -m tianyi.models.fakevace_22_fp32_conv.infer "$@"
