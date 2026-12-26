#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wgan-graphs -m tianyi.platforms.MLU_590.wgan_molecular_graphs.infer "$@"
