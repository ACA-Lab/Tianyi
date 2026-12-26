#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vqgan-imagenet -m tianyi.platforms.MLU_590.vqgan_imagenet_f16_16384.infer "$@"
