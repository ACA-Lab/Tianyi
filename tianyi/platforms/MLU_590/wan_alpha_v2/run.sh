#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-alpha-v2 -m tianyi.platforms.MLU_590.wan_alpha_v2.infer "$@"
