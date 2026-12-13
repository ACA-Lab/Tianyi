#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-lora-fp16 -m tianyi.platforms.MLU_590.strangerzone_flux_isometric_3d.infer "$@"
