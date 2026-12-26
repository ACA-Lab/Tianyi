#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python3 -m tianyi.models.flux_lumiere_alpha_beta.infer "$@"
