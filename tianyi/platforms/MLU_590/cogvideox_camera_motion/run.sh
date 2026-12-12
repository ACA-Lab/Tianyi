#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-camera-motion -m tianyi.platforms.MLU_590.cogvideox_camera_motion.infer "$@"
