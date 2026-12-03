#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-mmlu python -m tianyi.models.llama_3_2_1b_instruct.infer "$@"
