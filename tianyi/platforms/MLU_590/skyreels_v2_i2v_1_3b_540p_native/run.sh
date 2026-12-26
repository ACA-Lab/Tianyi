#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v2-i2v -m tianyi.models.skyreels_v2_i2v_1_3b_540p_native.infer "$@"
