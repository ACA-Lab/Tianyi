#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack -m tianyi.platforms.MLU_590.wan22_animate_q6_k.infer "$@"
