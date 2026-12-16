#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/inat-flowers/prepare
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.crypto_gan.infer "$@"
