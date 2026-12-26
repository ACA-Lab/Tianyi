#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-arcshot -m tianyi.platforms.MLU_590.wan22_i2v_arcshot.infer "$@"
