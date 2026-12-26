#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-no-tf32 -m tianyi.platforms.MLU_590.flux_white_background_author.infer "$@"
