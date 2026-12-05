#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-push-in -m tianyi.platforms.MLU_590.wan21_motion_camera_push_in.infer "$@"
