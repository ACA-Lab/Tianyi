#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-bernini -m tianyi.platforms.MLU_590.wan22_bernini_fp8.infer "$@"
