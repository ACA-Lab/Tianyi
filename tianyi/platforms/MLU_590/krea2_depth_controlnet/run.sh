#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --krea2-depth-controlnet -m tianyi.platforms.MLU_590.krea2_depth_controlnet.infer "$@"
