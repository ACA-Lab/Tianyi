#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --video-036 -m tianyi.platforms.MLU_590.vdo_animov_512x.infer "$@"
