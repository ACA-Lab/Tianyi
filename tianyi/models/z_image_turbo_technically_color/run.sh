#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers0371 python -m tianyi.models.z_image_turbo_technically_color.infer "$@"
