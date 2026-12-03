#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-davis-pose python -m tianyi.models.ltx097_pose_control.infer "$@"
