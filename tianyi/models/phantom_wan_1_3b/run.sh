#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-phantom python -m tianyi.models.phantom_wan_1_3b.infer "$@"
