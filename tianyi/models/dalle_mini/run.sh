#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-dalle-jax python3 -m tianyi.models.dalle_mini.infer "$@"
