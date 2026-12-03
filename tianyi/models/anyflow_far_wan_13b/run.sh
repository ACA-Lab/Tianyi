#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-anyflow040 python -m tianyi.models.anyflow_far_wan_13b.infer "$@"
