#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --stepvideo-ti2v -m tianyi.platforms.MLU_590.stepvideo_ti2v.infer "$@"
