#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers038-tr581 python -m tianyi.models.ltx23_distilled_diffusers_i2v.infer "$@"
