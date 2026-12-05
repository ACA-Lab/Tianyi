#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-one-to-all python -m tianyi.models.one_to_all_14b.infer "$@"
