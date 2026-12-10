#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuanimage21 -m tianyi.platforms.MLU_590.hunyuanimage21.infer "$@"
