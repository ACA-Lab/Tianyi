#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-portrait -m tianyi.platforms.MLU_590.hunyuan_portrait.infer "$@"
