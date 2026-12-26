#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-schnell-dev-fp8 -m tianyi.platforms.MLU_590.flux_schnell_dev_merged_fp8.infer "$@"
