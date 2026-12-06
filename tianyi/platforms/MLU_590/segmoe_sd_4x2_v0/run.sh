#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --segmoe -m tianyi.platforms.MLU_590.segmoe_sd_4x2_v0.infer "$@"
