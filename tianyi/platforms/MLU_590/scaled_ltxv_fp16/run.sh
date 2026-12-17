#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-scaled-ltxv -m tianyi.platforms.MLU_590.scaled_ltxv_fp16.infer "$@"
