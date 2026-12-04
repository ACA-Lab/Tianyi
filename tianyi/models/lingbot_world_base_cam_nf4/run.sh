#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lingbot-world-nf4 python -m tianyi.models.lingbot_world_base_cam_nf4.infer "$@"
