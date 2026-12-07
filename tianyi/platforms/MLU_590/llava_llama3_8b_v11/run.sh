#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --llava-caption -m tianyi.platforms.MLU_590.llava_llama3_8b_v11.infer "$@"
