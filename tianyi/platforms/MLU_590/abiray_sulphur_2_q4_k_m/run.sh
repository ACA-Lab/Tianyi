#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sulphur-gguf -m tianyi.platforms.MLU_590.abiray_sulphur_2_q4_k_m.infer "$@"
