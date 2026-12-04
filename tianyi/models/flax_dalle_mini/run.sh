#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-dalle-legacy python -m tianyi.models.flax_dalle_mini.infer "$@"
