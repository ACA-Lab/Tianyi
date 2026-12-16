#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nunchaku-flux-v2 -m tianyi.platforms.MLU_590.cenkrechro_svdq.infer "$@"
