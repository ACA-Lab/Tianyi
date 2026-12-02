#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx python -m tianyi.models.flux2_klein_base_9b_nvfp4_edit.infer "$@"
