#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-xformers029p2 env PYTHONPATH=/opt/tianyi/xformers-029p2:/opt/tianyi/transformers-4.56 python -m tianyi.models.t2i_adapter_canny_sdxl.infer "$@"
