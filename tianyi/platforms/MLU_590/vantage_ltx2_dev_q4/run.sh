#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-gguf-rope -m tianyi.platforms.MLU_590.vantage_ltx2_dev_q4.infer "$@"
