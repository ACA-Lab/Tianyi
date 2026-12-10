#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fastwan-vsa -m tianyi.platforms.MLU_590.fastwan21_t2v_1_3b.infer "$@"
