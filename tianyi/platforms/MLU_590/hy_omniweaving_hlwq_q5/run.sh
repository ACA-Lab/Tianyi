#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --omniweaving-q5 -m tianyi.platforms.MLU_590.hy_omniweaving_hlwq_q5.infer "$@"
