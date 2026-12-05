#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lvd python -m tianyi.models.llm_grounded_video_diffusion.infer "$@"
