#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf env PYTHONPATH=/opt/ComfyUI python -m tianyi.models.wan_umt5_q4_k_m.infer "$@"
