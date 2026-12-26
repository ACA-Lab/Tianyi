#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx -m tianyi.platforms.MLU_590.fal_ltx_audio_reactive.infer "$@"
