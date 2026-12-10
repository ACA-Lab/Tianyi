#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-fun-5b-control -m tianyi.platforms.MLU_590.wan22_fun_5b_control.infer "$@"
