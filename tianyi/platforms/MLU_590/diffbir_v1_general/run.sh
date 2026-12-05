#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffbir-v1 -m tianyi.platforms.MLU_590.diffbir_v1_general.infer "$@"
