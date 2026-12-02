#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039 python -m tianyi.models.sdxl_refiner_1_img2img.infer "$@"
