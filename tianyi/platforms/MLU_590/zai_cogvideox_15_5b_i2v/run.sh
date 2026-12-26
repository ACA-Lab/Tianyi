#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-15-i2v -m tianyi.platforms.MLU_590.zai_cogvideox_15_5b_i2v.infer "$@"
