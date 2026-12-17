#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ltx-video-edit -m tianyi.platforms.MLU_590.ltx23_black_magic.infer "$@"
