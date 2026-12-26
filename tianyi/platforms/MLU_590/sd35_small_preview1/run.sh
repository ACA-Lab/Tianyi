#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd35-small -m tianyi.platforms.MLU_590.sd35_small_preview1.infer "$@"
