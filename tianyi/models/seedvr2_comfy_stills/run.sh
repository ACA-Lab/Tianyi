#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-seedvr2-comfy-stills \
    python -m tianyi.models.seedvr2_comfy_stills.infer "$@"
