#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-de-turbo -m tianyi.platforms.MLU_590.z_image_de_turbo.infer "$@"
