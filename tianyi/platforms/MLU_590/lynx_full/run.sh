#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lynx-full -m tianyi.platforms.MLU_590.lynx_full.infer "$@"
