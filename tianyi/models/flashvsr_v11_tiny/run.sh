#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-flashvsr python -m tianyi.models.flashvsr_v11_tiny.infer "$@"
