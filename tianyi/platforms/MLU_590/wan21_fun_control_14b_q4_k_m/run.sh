#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-fun-control -m tianyi.platforms.MLU_590.wan21_fun_control_14b_q4_k_m.infer "$@"
