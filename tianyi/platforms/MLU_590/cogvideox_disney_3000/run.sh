#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-disney-3000 -m tianyi.platforms.MLU_590.cogvideox_disney_3000.infer "$@"
