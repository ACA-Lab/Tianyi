#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --leejet-z-image -m tianyi.platforms.MLU_590.leejet_z_image_turbo_q3_k.infer "$@"
