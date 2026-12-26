#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-a14b-int8 -m tianyi.platforms.MLU_590.wan22_t2v_a14b.infer "$@"
