#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-ti2v-native -m tianyi.platforms.MLU_590.wan22_ti2v_5b_native.infer "$@"
