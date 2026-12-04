#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-qwen2vl-flux python -m tianyi.models.qwen2vl_flux.infer "$@"
