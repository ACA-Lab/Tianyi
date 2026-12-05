#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-vace -m tianyi.platforms.MLU_590.wan21_vace_14b.infer "$@"
