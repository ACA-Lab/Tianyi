#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-lora-fused -m tianyi.platforms.MLU_590.shakker_flux_vector_journey.infer "$@"
