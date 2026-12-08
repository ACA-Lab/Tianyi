#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --versatile-diffusion -m tianyi.platforms.MLU_590.versatile_diffusion_dual_guided.infer "$@"
