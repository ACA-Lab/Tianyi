#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --trellis2 -m tianyi.platforms.MLU_590.trellis2_4b.infer "$@"
