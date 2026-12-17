#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-modelopt-fp8 -m tianyi.platforms.MLU_590.nvidia_wan22_t2v_a14b_fp8.infer "$@"
