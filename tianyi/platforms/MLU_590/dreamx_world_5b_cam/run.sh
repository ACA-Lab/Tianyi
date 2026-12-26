#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dreamx-world -m tianyi.platforms.MLU_590.dreamx_world_5b_cam.infer "$@"
