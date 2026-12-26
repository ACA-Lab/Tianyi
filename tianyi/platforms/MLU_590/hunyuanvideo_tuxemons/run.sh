#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-video-diffusers -m tianyi.platforms.MLU_590.hunyuanvideo_tuxemons.infer "$@"
