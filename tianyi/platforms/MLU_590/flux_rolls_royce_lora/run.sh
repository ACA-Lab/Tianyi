#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-diffusers036 -m tianyi.platforms.MLU_590.flux_rolls_royce_lora.infer "$@"
