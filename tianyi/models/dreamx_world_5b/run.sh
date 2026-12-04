#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-dreamx-world python -m tianyi.models.dreamx_world_5b.infer "$@"
