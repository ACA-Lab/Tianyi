#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-omniweaving python -m tianyi.models.hy_omniweaving_hlwq_q5.infer "$@"
