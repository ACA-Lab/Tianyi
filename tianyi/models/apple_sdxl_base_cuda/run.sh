#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-sdxl-watermark python -m tianyi.models.apple_sdxl_base_cuda.infer "$@"
