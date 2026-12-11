#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --phantom-wan -m tianyi.platforms.MLU_590.phantom_wan_1_3b.infer "$@"
