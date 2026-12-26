#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mmd-036 -m tianyi.platforms.MLU_590.mmd_v1_18_alpha.infer "$@"
