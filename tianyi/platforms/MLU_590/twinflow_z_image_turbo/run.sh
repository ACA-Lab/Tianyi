#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --twinflow -m tianyi.platforms.MLU_590.twinflow_z_image_turbo.infer "$@"
