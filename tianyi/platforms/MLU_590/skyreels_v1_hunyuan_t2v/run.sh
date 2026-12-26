#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v1-t2v -m tianyi.platforms.MLU_590.skyreels_v1_hunyuan_t2v.infer "$@"
