#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-turbo-aio -m tianyi.platforms.MLU_590.z_image_turbo_aio.infer "$@"
