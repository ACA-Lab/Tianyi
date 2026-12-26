#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --svd040-native -m tianyi.platforms.MLU_590.model_hub_svd_xt.infer "$@"
