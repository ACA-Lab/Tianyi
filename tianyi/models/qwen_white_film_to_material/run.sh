#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr456 env PYTHONPATH=/opt/tianyi/transformers-4.56 python -m tianyi.models.qwen_white_film_to_material.infer "$@"
