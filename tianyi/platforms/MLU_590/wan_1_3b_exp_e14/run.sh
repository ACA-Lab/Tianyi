#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-t2v-diffusers -m tianyi.platforms.MLU_590.wan_1_3b_exp_e14.infer "$@"
