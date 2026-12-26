#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
bernini=/opt/tianyi/bernini
export TIANYI_MUXI_PYTHONPATH="/opt/tianyi/diffusers-0.35:$bernini/transformers-4.57.3:$bernini/mlx:$bernini/deps:/opt/tianyi/imageio-2.38:$bernini/renderer-deps:$bernini/renderer:$bernini/veomni"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bernini_r_mlx_int4.infer "$@"
