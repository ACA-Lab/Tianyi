#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lightx2v-wan-i2v -m tianyi.platforms.MLU_590.wan21_i2v_14b_native_480p.infer "$@"
