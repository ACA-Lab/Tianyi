#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-frame-export -m tianyi.platforms.MLU_590.remade_robot_face_reveal.infer "$@"
