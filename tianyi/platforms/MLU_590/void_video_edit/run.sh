#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --void -m tianyi.platforms.MLU_590.void_video_edit.infer "$@"
