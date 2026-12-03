#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hunyuan3d2 python -m tianyi.models.hunyuan3d_2mini_turbo.infer "$@"
