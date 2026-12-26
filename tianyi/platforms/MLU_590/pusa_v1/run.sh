#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pusa-v1 -m tianyi.platforms.MLU_590.pusa_v1.infer "$@"
