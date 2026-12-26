#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" -m tianyi.platforms.MLU_590.dreamlike_diffusion_1_0.infer "$@"
