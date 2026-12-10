#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-longcat -m tianyi.platforms.MLU_590.wan21_longcat_step1000.infer "$@"
