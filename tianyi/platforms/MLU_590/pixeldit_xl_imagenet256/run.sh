#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pixeldit-xl-imagenet256 -m tianyi.platforms.MLU_590.pixeldit_xl_imagenet256.infer "$@"
