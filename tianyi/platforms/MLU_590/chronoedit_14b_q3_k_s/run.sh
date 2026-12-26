#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-chronoedit -m tianyi.platforms.MLU_590.chronoedit_14b_q3_k_s.infer "$@"
