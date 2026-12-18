#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v2-i2v-14b -m tianyi.models.skyreels_v2_i2v_14b_720p_native.infer "$@"
