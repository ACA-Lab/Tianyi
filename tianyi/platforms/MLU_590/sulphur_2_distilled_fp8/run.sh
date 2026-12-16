#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sulphur -m tianyi.platforms.MLU_590.sulphur_2_distilled_fp8.infer "$@"
