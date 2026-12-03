#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers040-tr581 python -m tianyi.models.z_image_turbo_art.infer "$@"
