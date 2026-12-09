#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-vantage-scail2 -m tianyi.platforms.MLU_590.vantage_scail2_q4_k_m.infer "$@"
