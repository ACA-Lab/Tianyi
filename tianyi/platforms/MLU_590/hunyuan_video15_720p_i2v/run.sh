#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-video15-i2v -m tianyi.platforms.MLU_590.hunyuan_video15_720p_i2v.infer "$@"
