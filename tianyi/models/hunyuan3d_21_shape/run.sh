#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hunyuan3d21 python -m tianyi.models.hunyuan3d_21_shape.infer "$@"
