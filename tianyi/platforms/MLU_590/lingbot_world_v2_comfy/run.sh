#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-lingbot-world -m tianyi.platforms.MLU_590.lingbot_world_v2_comfy.infer "$@"
