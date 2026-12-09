#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2 -m tianyi.platforms.MLU_590.nhathoang_klein_9b_matching_pose.infer "$@"
