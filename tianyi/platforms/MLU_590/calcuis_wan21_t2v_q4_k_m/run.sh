#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-calcuis-wan -m tianyi.platforms.MLU_590.calcuis_wan21_t2v_q4_k_m.infer "$@"
