#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers039-no-tf32 -m tianyi.platforms.MLU_590.runway_stable_diffusion_v1_5.infer "$@"
