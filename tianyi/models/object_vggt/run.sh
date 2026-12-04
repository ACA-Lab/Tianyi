#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-object-vggt python -m tianyi.models.object_vggt.infer "$@"
