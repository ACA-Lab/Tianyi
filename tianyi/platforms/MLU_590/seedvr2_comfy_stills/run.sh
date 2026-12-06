#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --seedvr2-comfy -m tianyi.platforms.MLU_590.seedvr2_comfy_stills.infer "$@"
