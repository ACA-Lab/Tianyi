#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --animov -m tianyi.platforms.MLU_590.animov_0_1_1.infer "$@"
