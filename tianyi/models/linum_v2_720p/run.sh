#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-linum-v2 python -m tianyi.models.linum_v2_720p.infer "$@"
