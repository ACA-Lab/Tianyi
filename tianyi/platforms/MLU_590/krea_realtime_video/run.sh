#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --krea-modular -m tianyi.platforms.MLU_590.krea_realtime_video.infer "$@"
