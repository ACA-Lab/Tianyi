#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-0185 -m tianyi.platforms.MLU_590.openflux_1_fp8.infer "$@"
