#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nunchaku-z-image -m tianyi.platforms.MLU_590.nunchaku_z_image_turbo.infer "$@"
