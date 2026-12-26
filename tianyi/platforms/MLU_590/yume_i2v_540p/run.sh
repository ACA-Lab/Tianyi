#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --yume-i2v-540p -m tianyi.platforms.MLU_590.yume_i2v_540p.infer "$@"
