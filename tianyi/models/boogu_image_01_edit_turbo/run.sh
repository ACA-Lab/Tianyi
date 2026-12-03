#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-boogu python -m tianyi.models.boogu_image_01_edit_turbo.infer "$@"
