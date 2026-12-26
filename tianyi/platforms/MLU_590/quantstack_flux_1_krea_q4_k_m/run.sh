#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-quantstack -m tianyi.platforms.MLU_590.quantstack_flux_1_krea_q4_k_m.infer "$@"
