#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mmlu -m tianyi.platforms.MLU_590.llm_jp_3_1_8b.infer "$@"
