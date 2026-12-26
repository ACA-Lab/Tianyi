#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --svd039-native -m tianyi.platforms.MLU_590.vdo_svd_xt_1_1.infer "$@"
