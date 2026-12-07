#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --meshgpt -m tianyi.platforms.MLU_590.meshgpt_preview.infer "$@"
