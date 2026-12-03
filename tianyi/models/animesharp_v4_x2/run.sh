#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-spandrel041 python -m tianyi.models.animesharp_v4_x2.infer "$@"
