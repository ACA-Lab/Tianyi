#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr457 python3 -m tianyi.models.shakker_flux_children_simple_sketch.infer "$@"
