#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-photomaker-v1 python -m tianyi.models.photomaker_v1.infer "$@"
