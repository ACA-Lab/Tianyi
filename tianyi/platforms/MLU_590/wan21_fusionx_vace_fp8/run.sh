#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack -m tianyi.platforms.MLU_590.wan21_fusionx_vace_fp8.infer "$@"
