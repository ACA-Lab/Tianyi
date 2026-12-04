#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-abot-world python -m tianyi.models.abot_world_0_5b_lf.infer "$@"
