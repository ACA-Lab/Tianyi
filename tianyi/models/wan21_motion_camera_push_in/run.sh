#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-workflows python -m tianyi.models.wan21_motion_camera_push_in.infer "$@"
