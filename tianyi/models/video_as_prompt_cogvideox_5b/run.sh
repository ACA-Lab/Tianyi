#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-video-as-prompt python -m tianyi.models.video_as_prompt_cogvideox_5b.infer "$@"
