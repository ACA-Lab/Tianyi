#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan3d21 -m tianyi.platforms.MLU_590.hunyuan3d_21_shape.infer "$@"
