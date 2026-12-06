#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ddpm -m tianyi.platforms.MLU_590.volodymyr_butterfly_ddpm.infer "$@"
