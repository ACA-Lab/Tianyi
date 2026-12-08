#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-ingredients -m tianyi.platforms.MLU_590.ltx_best_face_id.infer "$@"
