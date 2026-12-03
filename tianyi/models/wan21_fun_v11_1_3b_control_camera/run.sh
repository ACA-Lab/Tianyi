#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan21-fun-camera python -m tianyi.models.wan21_fun_v11_1_3b_control_camera.infer "$@"
