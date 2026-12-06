#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mmlu-tr581 -m tianyi.platforms.MLU_590.t5gemma_2b_ul2_it.infer "$@"
