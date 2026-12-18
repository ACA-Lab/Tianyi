#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-qwen-2509-workflow -m tianyi.platforms.MLU_590.qwen_edit_2509_workflow.infer "$@"
