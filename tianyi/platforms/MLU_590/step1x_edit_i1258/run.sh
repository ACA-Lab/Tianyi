#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --step1x-i1258 -m tianyi.platforms.MLU_590.step1x_edit_i1258.infer "$@"
