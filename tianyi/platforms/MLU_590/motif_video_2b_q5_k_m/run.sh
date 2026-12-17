#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --motif-gguf -m tianyi.platforms.MLU_590.motif_video_2b_q5_k_m.infer "$@"
