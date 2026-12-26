#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd15-diffusers030 -m tianyi.platforms.MLU_590.dungeons_and_diffusion.infer "$@"
