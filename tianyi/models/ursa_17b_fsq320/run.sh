#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ursa python -m tianyi.models.ursa_17b_fsq320.infer "$@"
