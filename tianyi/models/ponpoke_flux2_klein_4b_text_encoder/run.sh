#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr581 python -m tianyi.models.ponpoke_flux2_klein_4b_text_encoder.infer "$@"
