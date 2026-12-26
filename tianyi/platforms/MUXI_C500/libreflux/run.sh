#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
# OmniGen also uses Diffusers 0.30.3 and Transformers 4.45.2.
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/omnigen:/opt/tianyi/accelerate-1.15:/opt/tianyi/sdxl-lora-legacy
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.libreflux.infer "$@"
