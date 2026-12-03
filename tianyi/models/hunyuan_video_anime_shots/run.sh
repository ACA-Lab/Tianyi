#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hunyuan-video python -m tianyi.models.hunyuan_video_anime_shots.infer "$@"
