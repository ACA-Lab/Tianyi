#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-klein-base-9b-nvfp4 -m tianyi.platforms.MLU_590.flux2_klein_base_9b_nvfp4_edit.infer "$@"
