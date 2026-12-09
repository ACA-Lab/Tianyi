#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lhm -m tianyi.platforms.MLU_590.lhm_1b_hf.infer "$@"
