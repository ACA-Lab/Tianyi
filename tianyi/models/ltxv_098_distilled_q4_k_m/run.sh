#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-distilled-gguf python -m tianyi.models.ltxv_098_distilled_q4_k_m.infer "$@"
