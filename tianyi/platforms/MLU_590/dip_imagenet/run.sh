#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dip-imagenet -m tianyi.platforms.MLU_590.dip_imagenet.infer "$@"
