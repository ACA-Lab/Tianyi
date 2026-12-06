#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --shapes3d -m tianyi.platforms.MLU_590.scoresdeve_ema_shapes3d64.infer "$@"
