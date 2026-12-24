#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --deci-v2 -m tianyi.platforms.MLU_590.deci_diffusion_v2.infer "$@"
