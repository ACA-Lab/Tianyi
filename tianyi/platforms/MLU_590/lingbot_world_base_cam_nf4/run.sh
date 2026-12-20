#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lingbot-world-nf4 -m tianyi.platforms.MLU_590.lingbot_world_base_cam_nf4.infer "$@"
