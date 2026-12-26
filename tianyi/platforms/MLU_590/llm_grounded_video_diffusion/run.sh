#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lvd -m tianyi.platforms.MLU_590.llm_grounded_video_diffusion.infer "$@"
