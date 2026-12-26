#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nv-generate -m tianyi.platforms.MLU_590.nv_generate_mr_brain.infer "$@"
