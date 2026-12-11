#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --video-as-prompt -m tianyi.platforms.MLU_590.video_as_prompt_cogvideox_5b.infer "$@"
