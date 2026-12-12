#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-edit-plugins env PYTHONPATH=/workspace:/opt/ComfyUI python -m tianyi.models.calcuis_hyvid_fast_q4_0.infer "$@"
