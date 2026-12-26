#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lumina-video -m tianyi.platforms.MLU_590.lumina_video.infer "$@"
