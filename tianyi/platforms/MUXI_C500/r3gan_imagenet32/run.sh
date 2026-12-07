#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/r3gan
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.r3gan_imagenet32.infer "$@"
