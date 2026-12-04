#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-show-1     env PYTHONPATH=/opt/tianyi/show-1:/opt/tianyi/yume-deps     python -m tianyi.models.zeroscope_v2_xl.infer "$@"
