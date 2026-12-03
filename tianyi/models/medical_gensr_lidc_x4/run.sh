#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-medical-sr python -m tianyi.models.medical_gensr_lidc_x4.infer "$@"
