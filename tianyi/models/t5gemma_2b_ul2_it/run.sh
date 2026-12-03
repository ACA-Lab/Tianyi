#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-mmlu-tr581 python -m tianyi.models.t5gemma_2b_ul2_it.infer "$@"
