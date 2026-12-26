#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --svi-wan22 -m tianyi.platforms.MLU_590.svi_wan22.infer "$@"
