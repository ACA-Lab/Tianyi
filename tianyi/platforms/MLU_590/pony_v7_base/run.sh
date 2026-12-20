#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pony-v7 -m tianyi.platforms.MLU_590.pony_v7_base.infer "$@"
