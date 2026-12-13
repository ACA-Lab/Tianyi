#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-flux-gguf -m tianyi.platforms.MLU_590.flux_lumiere_alpha_beta.infer "$@"
