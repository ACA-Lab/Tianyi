#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusion-as-shader -m tianyi.platforms.MLU_590.diffusion_as_shader.infer "$@"
