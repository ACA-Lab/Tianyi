#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --srpo-refine -m tianyi.platforms.MLU_590.srpo_refine_fp8.infer "$@"
