#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-krea2-outfit python3 -m tianyi.models.krea2_outfit_transfer.infer "$@"
