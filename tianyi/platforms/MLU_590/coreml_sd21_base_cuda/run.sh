#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sd21-base -m tianyi.platforms.MLU_590.coreml_sd21_base_cuda.infer "$@"
