#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-moviigen-gguf -m tianyi.platforms.MLU_590.moviigen_1_1_q4_k_m.infer "$@"
