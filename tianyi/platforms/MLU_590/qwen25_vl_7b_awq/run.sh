#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen25-vl-awq -m tianyi.platforms.MLU_590.qwen25_vl_7b_awq.infer "$@"
