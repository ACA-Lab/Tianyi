#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --anyflow-far -m tianyi.platforms.MLU_590.anyflow_far_wan_13b.infer "$@"
