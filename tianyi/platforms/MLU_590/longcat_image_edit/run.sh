#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --longcat-image-offload -m tianyi.platforms.MLU_590.longcat_image_edit.infer "$@"
