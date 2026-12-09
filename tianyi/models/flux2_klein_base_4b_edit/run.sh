#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039 env TIANYI_FLUX2_DEVICE="${TIANYI_FLUX2_DEVICE:-}" PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56 python -m tianyi.models.flux2_klein_base_4b_edit.infer "$@"
