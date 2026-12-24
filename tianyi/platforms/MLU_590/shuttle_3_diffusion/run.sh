#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-lora039 -m tianyi.platforms.MLU_590.shuttle_3_diffusion.infer "$@"
