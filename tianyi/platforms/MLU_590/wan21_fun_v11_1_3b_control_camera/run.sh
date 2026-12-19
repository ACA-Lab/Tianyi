#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-fun-inp -m tianyi.platforms.MLU_590.wan21_fun_v11_1_3b_control_camera.infer "$@"
