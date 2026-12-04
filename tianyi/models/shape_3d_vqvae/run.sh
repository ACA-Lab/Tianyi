#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-shape-vqvae python -m tianyi.models.shape_3d_vqvae.infer "$@"
