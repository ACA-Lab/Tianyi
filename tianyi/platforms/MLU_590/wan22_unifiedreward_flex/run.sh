#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-unifiedreward -m tianyi.platforms.MLU_590.wan22_unifiedreward_flex.infer "$@"
