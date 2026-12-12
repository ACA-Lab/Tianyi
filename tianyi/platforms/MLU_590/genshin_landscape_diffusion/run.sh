#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers039-transformers457 -m tianyi.platforms.MLU_590.genshin_landscape_diffusion.infer "$@"
