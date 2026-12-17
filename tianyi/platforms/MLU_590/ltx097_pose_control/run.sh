#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../../.." && pwd)
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
mkdir -p "$outputs"
temp=$(mktemp -d "$outputs/ltx-pose.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
cache="/outputs/${temp##*/}"
module=tianyi.platforms.MLU_590.ltx097_pose_control

# Use the same CPU VAE build that encoded the A100 pose guides.
"$root/scripts/run_a100.sh" a100-cu124-py310-cpu /opt/comfy/bin/python -m "$module.encode" "$cache" "$@"
"$root/scripts/run_mlu590.sh" --ltx097-pose -m "$module.infer" "$cache"
