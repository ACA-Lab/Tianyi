#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-watermark -m tianyi.platforms.MLU_590.apple_sdxl_base_cuda.infer "$@"
