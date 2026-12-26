#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ernie-image -m tianyi.platforms.MLU_590.ernie_image_turbo.infer "$@"
