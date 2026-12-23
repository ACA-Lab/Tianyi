#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hy3d-bench -m tianyi.platforms.MLU_590.hy3d_bench_2048.infer "$@"
