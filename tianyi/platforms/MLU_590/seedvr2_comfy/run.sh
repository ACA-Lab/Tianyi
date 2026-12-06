#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --seedvr2-comfy-video -m tianyi.platforms.MLU_590.seedvr2_comfy.infer "$@"
