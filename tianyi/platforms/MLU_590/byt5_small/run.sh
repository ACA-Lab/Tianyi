#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --byt5 -m tianyi.platforms.MLU_590.byt5_small.infer "$@"
