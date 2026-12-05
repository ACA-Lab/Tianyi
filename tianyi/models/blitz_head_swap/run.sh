#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-bfs-head-swap python -m tianyi.models.blitz_head_swap.infer "$@"
