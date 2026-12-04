#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan21-wrapper python -m tianyi.models.remade_fantasy_landscapes.infer "$@"
