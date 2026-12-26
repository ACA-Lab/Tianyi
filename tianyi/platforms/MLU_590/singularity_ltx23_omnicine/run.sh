#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-colorizer -m tianyi.platforms.MLU_590.singularity_ltx23_omnicine.infer "$@"
