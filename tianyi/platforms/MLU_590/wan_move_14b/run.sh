#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-move -m tianyi.platforms.MLU_590.wan_move_14b.infer "$@"
