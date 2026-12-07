#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --medical-sr -m tianyi.platforms.MLU_590.medical_gensr_lidc_x4.infer "$@"
