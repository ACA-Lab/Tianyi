#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.13:/opt/tianyi/imageio-2.38:/opt/tianyi/bernini/renderer-deps:/opt/tianyi/bernini/deps:/opt/tianyi/bernini/renderer:/opt/tianyi/bernini/veomni
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bernini_r_mlx_bf16.infer "$@"
