#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/accelerate-1.13:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ponpoke_flux2_klein_9b_text_encoder.infer "$@"
