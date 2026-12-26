#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-controlnet -m tianyi.platforms.MLU_590.flux_surface_normals_controlnet.infer "$@"
