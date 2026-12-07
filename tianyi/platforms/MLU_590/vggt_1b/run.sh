#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vggt-1b -m tianyi.platforms.MLU_590.vggt_1b.infer "$@"
