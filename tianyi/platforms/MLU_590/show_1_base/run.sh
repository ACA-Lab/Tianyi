#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --show-1 -m tianyi.platforms.MLU_590.show_1_base.infer "$@"
