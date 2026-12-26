#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-skyreels-i2v -m tianyi.platforms.MLU_590.wan21_humo_17b_q4_k_s.infer "$@"
