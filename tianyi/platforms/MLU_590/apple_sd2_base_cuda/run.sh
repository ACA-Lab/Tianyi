#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --apple-sd2-base -m tianyi.platforms.MLU_590.apple_sd2_base_cuda.infer "$@"
