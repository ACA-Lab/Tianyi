#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-anime-shots -m tianyi.platforms.MLU_590.hunyuan_video_anime_shots.infer "$@"
