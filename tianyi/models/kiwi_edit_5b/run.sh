#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kiwi-edit python -m tianyi.models.kiwi_edit_5b.infer "$@"
