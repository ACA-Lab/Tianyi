#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf env NVIDIA_TF32_OVERRIDE=0 python -m tianyi.models.unsloth_flux2_klein_base_4b_gguf.infer "$@"
