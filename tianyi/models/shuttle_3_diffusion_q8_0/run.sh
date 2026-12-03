#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers-gguf env PYTHONPATH=/opt/tianyi/gguf:/opt/tianyi/transformers457 python -m tianyi.models.shuttle_3_diffusion_q8_0.infer "$@"
