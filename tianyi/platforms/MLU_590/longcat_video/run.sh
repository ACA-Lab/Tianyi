#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --longcat-video -m tianyi.platforms.MLU_590.longcat_video.infer "$@"
