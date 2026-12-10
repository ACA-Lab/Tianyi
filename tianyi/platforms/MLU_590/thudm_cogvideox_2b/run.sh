#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-native -m tianyi.platforms.MLU_590.thudm_cogvideox_2b.infer "$@"
