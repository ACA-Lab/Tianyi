#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --blenderllm -m tianyi.platforms.MLU_590.blenderllm.infer "$@"
