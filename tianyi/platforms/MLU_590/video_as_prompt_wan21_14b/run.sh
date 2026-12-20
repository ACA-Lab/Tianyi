#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --video-as-prompt-wan -m tianyi.platforms.MLU_590.video_as_prompt_wan21_14b.infer "$@"
