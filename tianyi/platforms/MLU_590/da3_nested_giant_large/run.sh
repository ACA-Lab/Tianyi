#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --da3 -m tianyi.platforms.MLU_590.da3_nested_giant_large.infer "$@"
