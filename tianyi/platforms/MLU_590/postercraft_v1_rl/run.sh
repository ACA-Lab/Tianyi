#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --postercraft -m tianyi.platforms.MLU_590.postercraft_v1_rl.infer "$@"
