#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/shape-vqvae
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.shape_3d_vqvae.infer "$@"
