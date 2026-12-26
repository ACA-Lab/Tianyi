#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dalle-jax/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vqgan_imagenet_f16_16384.infer "$@"
