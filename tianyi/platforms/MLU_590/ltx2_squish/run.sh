#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ltx2-squish -m tianyi.platforms.MLU_590.ltx2_squish.infer "$@"
