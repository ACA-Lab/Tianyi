#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx23-deblur python -m tianyi.models.ltx23_chinese_drama_canny.infer "$@"
