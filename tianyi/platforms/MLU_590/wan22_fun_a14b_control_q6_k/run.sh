#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-control -m tianyi.platforms.MLU_590.wan22_fun_a14b_control_q6_k.infer "$@"
