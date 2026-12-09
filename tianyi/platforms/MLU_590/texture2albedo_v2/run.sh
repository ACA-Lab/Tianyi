#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-klein-037 -m tianyi.platforms.MLU_590.texture2albedo_v2.infer "$@"
