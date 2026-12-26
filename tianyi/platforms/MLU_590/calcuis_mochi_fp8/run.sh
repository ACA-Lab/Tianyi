#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-mochi -m tianyi.platforms.MLU_590.calcuis_mochi_fp8.infer "$@"
