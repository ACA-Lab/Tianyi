#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pusa-wan22 -m tianyi.platforms.MLU_590.pusa_wan22_v1.infer "$@"
