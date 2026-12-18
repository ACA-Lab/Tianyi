#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-single-t2v -m tianyi.platforms.MLU_590.wan21_native_t2v_1_3b.infer "$@"
