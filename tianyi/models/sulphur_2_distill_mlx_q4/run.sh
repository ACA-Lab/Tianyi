#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-sulphur-q4 python -m tianyi.models.sulphur_2_distill_mlx_q4.infer "$@"
