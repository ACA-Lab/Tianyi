#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-umt5 -m tianyi.platforms.MLU_590.wan_umt5_q4_k_m.infer "$@"
