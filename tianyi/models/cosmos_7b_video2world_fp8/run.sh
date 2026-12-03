#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx python -m tianyi.models.cosmos_7b_video2world_fp8.infer "$@"
