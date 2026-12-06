#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --div2k-dat -m tianyi.platforms.MLU_590.nomos8k_dat_x4.infer "$@"
