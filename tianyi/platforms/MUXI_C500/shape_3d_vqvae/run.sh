#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/shape-vqvae
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.shape_3d_vqvae.infer "$@"
