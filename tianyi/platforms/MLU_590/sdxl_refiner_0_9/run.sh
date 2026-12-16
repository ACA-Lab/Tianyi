#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers037-tr456 -m tianyi.platforms.MLU_590.sdxl_refiner_0_9.infer "$@"
