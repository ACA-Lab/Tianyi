#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --isotropic3d -m tianyi.platforms.MLU_590.isotropic3d.infer "$@"
