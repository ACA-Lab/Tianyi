#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-i2v-480p -m tianyi.platforms.MLU_590.wan21_i2v_14b_480p.infer "$@"
