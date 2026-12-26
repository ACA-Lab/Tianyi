#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-calcuis-hidream -m tianyi.platforms.MLU_590.calcuis_hidream_i1_full_q4_k_m.infer "$@"
