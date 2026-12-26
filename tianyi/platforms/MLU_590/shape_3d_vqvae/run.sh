#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --shape-vqvae -m tianyi.platforms.MLU_590.shape_3d_vqvae.infer "$@"
