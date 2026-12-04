#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-zero123plus python -m tianyi.models.zero123plus_v11.infer "$@"
