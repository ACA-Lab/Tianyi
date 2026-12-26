#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --zeroscope -m tianyi.platforms.MLU_590.zeroscope_v2_576w.infer "$@"
