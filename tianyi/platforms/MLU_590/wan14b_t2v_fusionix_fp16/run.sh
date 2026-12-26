#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-fusionix -m tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.infer "$@"
