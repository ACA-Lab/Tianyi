#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack-i2v -m tianyi.platforms.MLU_590.wan21_flf2v_q3_k_s.infer "$@"
