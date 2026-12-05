#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-flux-gguf -m tianyi.platforms.MLU_590.lllyasviel_flux_dev_q4_k_s.infer "$@"
