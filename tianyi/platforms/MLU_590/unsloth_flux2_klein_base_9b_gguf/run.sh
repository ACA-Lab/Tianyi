#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-flux2-edit -m tianyi.platforms.MLU_590.unsloth_flux2_klein_base_9b_gguf.infer "$@"
