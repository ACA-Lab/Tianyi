#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideox039 env PYTHONPATH=/opt/tianyi/transformers457 python -m tianyi.models.versatile_diffusion_dual_guided.infer "$@"
