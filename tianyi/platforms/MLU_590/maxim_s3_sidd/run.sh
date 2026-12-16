#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --maxim-sidd -m tianyi.platforms.MLU_590.maxim_s3_sidd.infer "$@"
