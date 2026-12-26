#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-quantstack-no-tf32 -m tianyi.platforms.MLU_590.phantom_wan14b_fusionx_q6_k_fp32_conv.infer "$@"
