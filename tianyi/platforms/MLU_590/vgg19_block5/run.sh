#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vgg19 -m tianyi.platforms.MLU_590.vgg19_block5.infer "$@"
