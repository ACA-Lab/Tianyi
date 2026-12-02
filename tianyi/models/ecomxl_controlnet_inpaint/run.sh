#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kolors-inpaint bash -ec '
    CUDA_VISIBLE_DEVICES="" python -m tianyi.models.rmbg2_masks.prepare "$@"
    exec python -m tianyi.models.ecomxl_controlnet_inpaint.infer "$@"
' bash "$@"
