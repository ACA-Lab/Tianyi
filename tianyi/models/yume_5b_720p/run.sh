#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-yume-5b python -m tianyi.models.yume_5b_720p.infer "$@"
