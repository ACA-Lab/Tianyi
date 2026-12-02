#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-alimama-flux bash -ec '
    author=$(python -m tianyi.models.alimama_flux_controlnet_inpainting.source)
    export PYTHONPATH="$author:$PYTHONPATH"
    exec python -m tianyi.models.alimama_flux_controlnet_inpainting.infer "$@"
' bash "$@"
