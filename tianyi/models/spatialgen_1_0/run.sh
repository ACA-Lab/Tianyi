#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-spatialgen python -m tianyi.models.spatialgen_1_0.infer "$@"
