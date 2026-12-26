#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kontext -m tianyi.platforms.MLU_590.isometric_game_assets_kontext_lora.infer "$@"
