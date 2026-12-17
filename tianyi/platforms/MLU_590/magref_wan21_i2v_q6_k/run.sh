#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack-i2v -m tianyi.platforms.MLU_590.magref_wan21_i2v_q6_k.infer "$@"
