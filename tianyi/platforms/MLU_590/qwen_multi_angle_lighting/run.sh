#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-edit-sequential -m tianyi.platforms.MLU_590.qwen_multi_angle_lighting.infer "$@"
