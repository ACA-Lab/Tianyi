#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --spatialgen -m tianyi.platforms.MLU_590.spatialgen_1_0.infer "$@"
