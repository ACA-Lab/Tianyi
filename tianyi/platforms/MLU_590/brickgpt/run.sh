#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --brickgpt -m tianyi.platforms.MLU_590.brickgpt.infer "$@"
