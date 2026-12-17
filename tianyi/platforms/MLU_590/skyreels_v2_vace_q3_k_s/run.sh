#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack -m tianyi.platforms.MLU_590.skyreels_v2_vace_q3_k_s.infer "$@"
