#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mmlu-tr450 -m tianyi.platforms.MLU_590.gemma_3_12b_it_qat.infer "$@"
