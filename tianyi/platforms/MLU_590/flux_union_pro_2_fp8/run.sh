#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-tr457 -m tianyi.platforms.MLU_590.flux_union_pro_2_fp8.infer "$@"
