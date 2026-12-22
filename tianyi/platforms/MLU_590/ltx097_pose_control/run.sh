#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../../.." && pwd)
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
mkdir -p "$outputs"
module=tianyi.platforms.MLU_590.ltx097_pose_control
cache=/outputs/pose-cache

encode_pose_guides() {
    "$root/scripts/run_a100.sh" a100-cu124-py310-cpu /opt/comfy/bin/python -m "$module.encode" "$cache" "$@"
}

case "${1:-}" in
    --encode-only)
        shift
        mkdir -p "$outputs/pose-cache"
        encode_pose_guides "$@"
        exit
        ;;
    --from-cache) ;;
    *)
        temp=$(mktemp -d "$outputs/ltx-pose.XXXXXXXX")
        trap 'rm -rf -- "$temp"' EXIT
        cache="/outputs/${temp##*/}"
        encode_pose_guides "$@"
        ;;
esac
"$root/scripts/run_mlu590.sh" --ltx097-pose -m "$module.infer" "$cache"
