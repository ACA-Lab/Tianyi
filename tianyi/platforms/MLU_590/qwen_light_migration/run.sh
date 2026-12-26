#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-qwen-light-migration -m tianyi.platforms.MLU_590.qwen_light_migration.infer "$@"
