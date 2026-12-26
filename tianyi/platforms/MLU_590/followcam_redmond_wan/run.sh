#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-followcam -m tianyi.platforms.MLU_590.followcam_redmond_wan.infer "$@"
