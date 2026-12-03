#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffbir-v1 python -m tianyi.models.diffbir_v1_general.infer "$@"
