#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --rinna -m tianyi.platforms.MLU_590.japanese_stable_diffusion.infer "$@"
