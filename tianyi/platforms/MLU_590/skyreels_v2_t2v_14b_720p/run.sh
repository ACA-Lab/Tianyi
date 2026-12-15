#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v2-diffusers -m tianyi.platforms.MLU_590.skyreels_v2_t2v_14b_720p.infer "$@"
