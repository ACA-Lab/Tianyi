#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-native-shards -m tianyi.platforms.MLU_590.wan22_i2pee_v4.infer "$@"
