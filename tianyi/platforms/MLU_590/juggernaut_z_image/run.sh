#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-juggernaut-z -m tianyi.platforms.MLU_590.juggernaut_z_image.infer "$@"
