#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-bonsai-mlx python -m tianyi.models.bonsai_image_ternary_4b_mlx.infer "$@"
