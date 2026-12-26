#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan3d1 -m tianyi.platforms.MLU_590.hunyuan3d_1.infer "$@"
