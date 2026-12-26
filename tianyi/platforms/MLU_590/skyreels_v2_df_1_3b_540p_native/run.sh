#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v2-df -m tianyi.models.skyreels_v2_df_1_3b_540p_native.infer "$@"
