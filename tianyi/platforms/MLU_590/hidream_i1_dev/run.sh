#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hidream-i1-dev -m tianyi.platforms.MLU_590.hidream_i1_dev.infer "$@"
