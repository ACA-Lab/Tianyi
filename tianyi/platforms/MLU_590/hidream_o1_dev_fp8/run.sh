#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hidream-o1-fp8 -m tianyi.platforms.MLU_590.hidream_o1_dev_fp8.infer "$@"
