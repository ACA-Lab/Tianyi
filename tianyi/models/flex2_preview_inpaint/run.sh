#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
"$root/scripts/run_a100.sh" a100-cu124-kolors-inpaint \
    env CUDA_VISIBLE_DEVICES="" python -m tianyi.models.rmbg2_masks.prepare "$@"
exec "$root/scripts/run_a100.sh" a100-cu124-flextools python -m tianyi.models.flex2_preview_inpaint.infer "$@"
